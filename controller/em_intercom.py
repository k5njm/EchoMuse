"""
em_intercom.py — Full-duplex LAN intercom bridge across EchoMuse devices
========================================================================

Routes hardware-AEC-cancelled 16 kHz mono mic frames (`0x01`) from every
participating Echo Dot into a per-device N-1 mixer, upsamples 16 kHz -> 48 kHz,
and streams 48 kHz mono S16_LE speaker frames (`0x02`) back to every OTHER
participating Echo Dot (~100-150 ms end-to-end LAN latency).

Supports:
  - Broadcast ("all" rooms) or targeted rooms (matched by device label / id)
  - Per-room RMS noise gate with hang time so silent rooms don't add hiss
  - Music ducking via em_player.interrupt() / resume_interrupted()
  - Courtesy chimes (`intercom_in` on start, `intercom_out` on leave/end)
  - Distinct pulsing cyan LED ring (dead-man TTL refreshed while live)
  - 4 clean termination paths:
      1. Action button single tap -> drops that Dot (ends all if <= 1 left)
      2. Action button long press -> ends for all rooms
      3. Voice ("Hey home, end intercom" / "leave intercom") while wake stays live
      4. Mutual-silence auto-timeout (60s) + max duration cap (10 min)
"""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import math
import time
from typing import Any

import numpy as np

log = logging.getLogger("echomuse.intercom")

# Audio framing constants
MIC_RATE = 16000
SPK_RATE = 48000
UPSAMPLE_FACTOR = SPK_RATE // MIC_RATE  # 3
MIC_FRAME_SAMPLES = 1280                # 80 ms @ 16 kHz
MIC_FRAME_BYTES = MIC_FRAME_SAMPLES * 2
SPK_PERIOD_SAMPLES = 2048               # 42.67 ms @ 48 kHz (matches em_wire.SPEAKER_BYTES)
SPK_PERIOD_BYTES = SPK_PERIOD_SAMPLES * 2

# Noise gate + safety timers
DEFAULT_GATE_RMS = 0.008                # normalized [-1, 1] S16 RMS threshold
DEFAULT_GATE_HANG_S = 0.45              # keep gate open 450 ms after speech drops
DEFAULT_IDLE_TIMEOUT_S = 60.0           # auto-end after 60 s of mutual silence
DEFAULT_MAX_DURATION_S = 600.0          # 10 min hard call cap
MIX_TICK_S = 0.04                       # 40 ms mixer tick (~2x faster than 80 ms mic frame)
LED_REFRESH_S = 2.5

# Pulsing cyan ring: unmistakable "live intercom mic" indicator (distinct from
# green listening, amber timer alarm, red mute, orange link loss).
INTERCOM_LED_ANIM: dict[str, Any] = {
    "pattern": "pulse",
    "colors": [[0, 210, 230]],
    "periodMs": 1400,
    "ttlSec": 7,
}


# ── Pure audio DSP helpers (importable without controller runtime) ───────────

def pcm_rms(pcm: bytes) -> float:
    """Normalized RMS in [0.0, 1.0] for S16_LE mono PCM."""
    if not pcm or len(pcm) < 2:
        return 0.0
    samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(samples * samples))) / 32768.0)


def upsample_16k_to_48k(samples_16k: np.ndarray, prev_sample: float = 0.0) -> tuple[bytes, float]:
    """Fast 3x linear upsample from 16 kHz float32/int16 to 48 kHz S16_LE bytes.

    Carries `prev_sample` across chunk boundaries so consecutive 80 ms frames
    join seamlessly without boundary clicks.
    """
    if samples_16k.size == 0:
        return b"", prev_sample
    x = samples_16k.astype(np.float32, copy=False)
    n = x.size
    out = np.empty(n * UPSAMPLE_FACTOR, dtype=np.float32)
    prev = np.empty(n, dtype=np.float32)
    prev[0] = prev_sample
    if n > 1:
        prev[1:] = x[:-1]
    # 3x linear interpolation: 1/3, 2/3, 1 between prev and x
    out[0::3] = prev * (2.0 / 3.0) + x * (1.0 / 3.0)
    out[1::3] = prev * (1.0 / 3.0) + x * (2.0 / 3.0)
    out[2::3] = x
    clipped = np.clip(np.rint(out), -32768, 32767).astype("<i2")
    return clipped.tobytes(), float(x[-1])


def mix_n_minus_one(
    frames_by_device: dict[str, bytes],
    target_device_id: str,
) -> np.ndarray | None:
    """Sum active 16 kHz S16_LE frames from all sources != target_device_id.

    Returns float32 array (clipped to int16 range) or None when no other room
    contributed audio this tick.
    """
    acc: np.ndarray | None = None
    for src_id, pcm in frames_by_device.items():
        if src_id == target_device_id or not pcm:
            continue
        n = (len(pcm) // 2) * 2
        if n == 0:
            continue
        arr = np.frombuffer(pcm[:n], dtype="<i2").astype(np.float32)
        if acc is None:
            acc = arr.copy()
        else:
            m = min(acc.size, arr.size)
            acc[:m] += arr[:m]
    if acc is None:
        return None
    np.clip(acc, -32768.0, 32767.0, out=acc)
    return acc


def resolve_device_ids(
    query: str | list[str] | None,
    devices: dict[str, Any],
    labels: dict[str, str],
    *,
    exclude_id: str | None = None,
) -> list[str]:
    """Resolve room names/device IDs (or 'all') against connected devices.

    Matches exact device_id, exact case-insensitive label, or substring of label.
    """
    connected = [did for did in devices.keys() if did != exclude_id]
    if query is None:
        return connected
    if isinstance(query, str):
        q = query.strip().lower()
        if not q or q in ("all", "everywhere", "everyone", "house", "home"):
            return connected
        terms = [t.strip() for t in q.replace(" and ", ",").split(",") if t.strip()]
    else:
        terms = [str(t).strip().lower() for t in query if str(t).strip()]
        if not terms or any(t in ("all", "everywhere", "everyone") for t in terms):
            return connected

    matched: list[str] = []
    seen: set[str] = set()
    for term in terms:
        # 1. Exact device_id or exact label
        hit = None
        for did in connected:
            lbl = (labels.get(did) or "").strip().lower()
            if did.lower() == term or lbl == term:
                hit = did
                break
        # 2. Substring match on label (e.g. "office" in "Home Office", "kitchen" in "Kitchen Echo")
        if hit is None:
            for did in connected:
                lbl = (labels.get(did) or "").strip().lower()
                if term and lbl and (term in lbl or lbl in term):
                    hit = did
                    break
        if hit and hit not in seen:
            matched.append(hit)
            seen.add(hit)
    return matched


# ── Live controller intercom manager ─────────────────────────────────────────

class _ParticipantState:
    def __init__(self, device_id: str) -> None:
        self.device_id = device_id
        self.in_queue: deque[bytes] = deque(maxlen=6)  # bounded ~480 ms jitter buffer
        self.out_buf = bytearray()
        self.prev_sample: float = 0.0
        self.gate_open_until: float = 0.0
        self.stream_started: bool = False


class IntercomManager:
    """Manages the active full-duplex intercom session across EchoMuse devices."""

    def __init__(
        self,
        *,
        idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
        max_duration_s: float = DEFAULT_MAX_DURATION_S,
        gate_rms: float = DEFAULT_GATE_RMS,
        gate_hang_s: float = DEFAULT_GATE_HANG_S,
    ) -> None:
        self._idle_timeout_s = idle_timeout_s
        self._max_duration_s = max_duration_s
        self._gate_rms = gate_rms
        self._gate_hang_s = gate_hang_s
        self._lock = asyncio.Lock()
        self._participants: dict[str, _ParticipantState] = {}
        self._origin_id: str | None = None
        self._started_at: float = 0.0
        self._last_speech_at: float = 0.0
        self._mix_task: asyncio.Task | None = None
        self._led_task: asyncio.Task | None = None

    @property
    def active(self) -> bool:
        return bool(self._participants)

    def is_participant(self, device_id: str) -> bool:
        return device_id in self._participants

    def status(self, labels: dict[str, str] | None = None) -> dict[str, Any]:
        now = time.monotonic()
        lbls = labels or {}
        if not self._participants:
            return {"active": False, "participants": []}
        return {
            "active": True,
            "origin": self._origin_id,
            "participants": [
                {"device_id": did, "label": lbls.get(did) or did}
                for did in self._participants
            ],
            "duration_s": round(now - self._started_at, 1),
            "idle_s": round(now - self._last_speech_at, 1),
            "idle_timeout_s": self._idle_timeout_s,
        }

    def feed_mic_pcm(self, device_id: str, pcm: bytes) -> None:
        """Non-blocking intake called from em_planes.handle_data on 0x01 frames."""
        p = self._participants.get(device_id)
        if p is None or not pcm:
            return
        now = time.monotonic()
        rms = pcm_rms(pcm)
        if rms >= self._gate_rms:
            p.gate_open_until = now + self._gate_hang_s
            self._last_speech_at = now
        if now <= p.gate_open_until:
            p.in_queue.append(pcm)

    async def start(
        self,
        *,
        origin: str | None = None,
        targets: str | list[str] | None = "all",
        wait_for_origin_turn: bool = False,
    ) -> dict[str, Any]:
        """Start (or replace) a full-duplex intercom session.

        When `wait_for_origin_turn=True` and the originating Echo is currently
        inside a voice turn (`voice_lock.locked()`), returns immediately after
        validation and activates the live audio bridge the moment that TTS turn
        finishes so the spoken confirmation never collides with the chime/mic.
        """
        import em_db as db
        import em_state

        async with self._lock:
            devices = dict(em_state.devices)
            if not devices:
                return {"ok": False, "error": "no_devices", "message": "No Echo devices connected."}

            labels = {
                row["device_id"]: (row["label"] or row["device_id"])
                for row in db.get_all_devices()
            }

            # Resolve origin device (optional — e.g. dashboard/HA can start without an origin)
            origin_id: str | None = None
            if origin:
                hits = resolve_device_ids(origin, devices, labels)
                if hits:
                    origin_id = hits[0]

            target_ids = resolve_device_ids(targets, devices, labels, exclude_id=origin_id)
            if not target_ids:
                if len(devices) <= 1:
                    return {
                        "ok": False,
                        "error": "need_two_devices",
                        "message": "Intercom needs at least two connected Echo devices.",
                    }
                return {
                    "ok": False,
                    "error": "no_matching_target",
                    "message": f"No connected Echo matched {targets!r}.",
                }

            all_ids: list[str] = []
            if origin_id and origin_id in devices:
                all_ids.append(origin_id)
            for tid in target_ids:
                if tid not in all_ids:
                    all_ids.append(tid)

            if len(all_ids) < 2:
                return {
                    "ok": False,
                    "error": "need_two_devices",
                    "message": "Intercom needs at least two connected Echo devices.",
                }

            origin_dev = devices.get(origin_id) if origin_id else None
            if wait_for_origin_turn and origin_dev is not None and origin_dev.voice_lock.locked():
                asyncio.create_task(
                    self._activate_after_turn(origin_id, all_ids, labels),
                    name="echomuse_intercom_deferred_start",
                )
            else:
                await self._activate_locked(origin_id, all_ids, labels)

            return {
                "ok": True,
                "origin": origin_id,
                "participants": [{"device_id": d, "label": labels.get(d, d)} for d in all_ids],
                "target_labels": [labels.get(d, d) for d in target_ids],
            }

    async def _activate_after_turn(
        self,
        origin_id: str,
        all_ids: list[str],
        labels: dict[str, str],
        max_wait_s: float = 5.0,
    ) -> None:
        import em_state

        deadline = time.monotonic() + max_wait_s
        while time.monotonic() < deadline:
            dev = em_state.devices.get(origin_id)
            if dev is None or not dev.voice_lock.locked():
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.1)
        async with self._lock:
            live_ids = [d for d in all_ids if d in em_state.devices]
            if len(live_ids) < 2:
                log.warning("[intercom] deferred start aborted — fewer than 2 devices connected")
                return
            await self._activate_locked(origin_id, live_ids, labels)

    async def _activate_locked(
        self,
        origin_id: str | None,
        all_ids: list[str],
        labels: dict[str, str],
    ) -> None:
        import em_player
        import em_state

        devices = dict(em_state.devices)

        # Tear down any existing session cleanly before starting the new one
        if self._participants:
            await self._stop_locked(reason="replaced", play_out_cue=False)

        now = time.monotonic()
        self._origin_id = origin_id
        self._started_at = now
        self._last_speech_at = now
        self._participants = {did: _ParticipantState(did) for did in all_ids}

        # Duck music, play courtesy chime on targets, light cyan ring, start continuous mic
        for did in all_ids:
            dev = devices.get(did)
            if dev is None:
                continue
            try:
                await em_player.interrupt(did)
            except Exception as err:  # noqa: BLE001
                log.debug("[%s] intercom interrupt skipped: %s", did, err)
            if dev.led_anim_capable:
                await dev.send_led_anim(INTERCOM_LED_ANIM)
            if did != origin_id:
                await self._play_intercom_cue(dev, opening=True)

        # Brief pause so target Dots hear the courtesy chime before live mic audio begins
        await asyncio.sleep(0.35)

        for did in all_ids:
            dev = devices.get(did)
            if dev is None:
                continue
            if "intercom" in (dev.capabilities or []):
                await dev.send_control({"type": "intercom_start"})
            else:
                log.warning("[%s] firmware lacks 'intercom' capability — listen-only or stream fallback", did)

        self._mix_task = asyncio.create_task(self._mix_loop(), name="echomuse_intercom_mix")
        self._led_task = asyncio.create_task(self._led_loop(), name="echomuse_intercom_led")

        log.info(
            "[intercom] started origin=%s participants=%s",
            labels.get(origin_id, origin_id),
            [labels.get(d, d) for d in all_ids],
        )

    async def drop_device(self, device_ref: str, *, reason: str = "dropped") -> dict[str, Any]:
        """Remove one device from the active intercom (ends all if <= 1 remains)."""
        import em_db as db
        import em_state

        async with self._lock:
            if not self._participants:
                return {"ok": False, "error": "not_active", "message": "No active intercom."}
            labels = {
                row["device_id"]: (row["label"] or row["device_id"])
                for row in db.get_all_devices()
            }
            active_devs = {did: em_state.devices.get(did) for did in self._participants}
            hits = resolve_device_ids(device_ref, active_devs, labels)
            if not hits:
                return {"ok": False, "error": "not_in_intercom", "message": f"{device_ref!r} is not in the intercom."}
            did = hits[0]

            if len(self._participants) <= 2:
                await self._stop_locked(reason=f"last_dropped:{did}", play_out_cue=True)
                return {"ok": True, "ended_all": True, "dropped": did}

            p = self._participants.pop(did, None)
            if p is not None:
                await self._teardown_participant(did, p, play_out_cue=True)
            log.info("[intercom] dropped %s (%s); remaining=%s", did, reason, list(self._participants))
            return {
                "ok": True,
                "ended_all": False,
                "dropped": did,
                "remaining": list(self._participants),
            }

    async def stop(self, *, reason: str = "stopped") -> dict[str, Any]:
        """Stop the active intercom for all rooms."""
        async with self._lock:
            if not self._participants:
                return {"ok": True, "was_active": False}
            await self._stop_locked(reason=reason, play_out_cue=True)
            return {"ok": True, "was_active": True}

    async def on_device_disconnect(self, device_id: str) -> None:
        if device_id in self._participants:
            await self.drop_device(device_id, reason="disconnected")

    async def _stop_locked(self, *, reason: str, play_out_cue: bool) -> None:
        log.info("[intercom] stopping session (%s), participants=%s", reason, list(self._participants))
        for task in (self._mix_task, self._led_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._mix_task = None
        self._led_task = None

        items = list(self._participants.items())
        self._participants.clear()
        self._origin_id = None

        for did, p in items:
            await self._teardown_participant(did, p, play_out_cue=play_out_cue)

    async def _teardown_participant(
        self, device_id: str, p: _ParticipantState, *, play_out_cue: bool
    ) -> None:
        import em_leds
        import em_player
        import em_state
        import em_wire

        dev = em_state.devices.get(device_id)
        if dev is not None:
            try:
                if "intercom" in (dev.capabilities or []):
                    await dev.send_control({"type": "intercom_stop"})
                if p.stream_started:
                    await dev.send_data(bytes([em_wire.SPEAKER_EOS_TYPE]))
                    await dev.send_control({"type": "speaker_flush"})
                if play_out_cue:
                    await self._play_intercom_cue(dev, opening=False)
                await em_leds.leds_turn_end(dev)
            except Exception as err:  # noqa: BLE001
                log.debug("[%s] intercom teardown error: %s", device_id, err)
        try:
            await em_player.resume_interrupted(device_id)
        except Exception as err:  # noqa: BLE001
            log.debug("[%s] intercom resume music error: %s", device_id, err)

    @staticmethod
    async def _play_intercom_cue(dev: Any, *, opening: bool) -> None:
        cue_name = "intercom_in" if opening else "intercom_out"
        if "intercom" in (dev.capabilities or []):
            await dev.play_cue(cue_name)
        elif getattr(dev, "wake_cue_capable", False):
            await dev.play_cue("wake")

    async def _led_loop(self) -> None:
        import em_state

        while self._participants:
            await asyncio.sleep(LED_REFRESH_S)
            for did in list(self._participants):
                dev = em_state.devices.get(did)
                if dev is not None and dev.led_anim_capable and not dev.voice_lock.locked():
                    try:
                        await dev.send_led_anim(INTERCOM_LED_ANIM)
                    except Exception:  # noqa: BLE001
                        pass

    async def _mix_loop(self) -> None:
        import em_state
        import em_wire

        while self._participants:
            await asyncio.sleep(MIX_TICK_S)
            now = time.monotonic()

            if (now - self._last_speech_at) >= self._idle_timeout_s:
                log.info("[intercom] idle timeout (%.0fs silence) — ending session", self._idle_timeout_s)
                asyncio.create_task(self.stop(reason="idle_timeout"))
                return
            if (now - self._started_at) >= self._max_duration_s:
                log.info("[intercom] max duration (%.0fs) reached — ending session", self._max_duration_s)
                asyncio.create_task(self.stop(reason="max_duration"))
                return

            # Pop at most one 80ms frame per source per tick
            tick_frames: dict[str, bytes] = {}
            for did, p in list(self._participants.items()):
                if p.in_queue:
                    tick_frames[did] = p.in_queue.popleft()
            if not tick_frames:
                continue

            for target_id, tp in list(self._participants.items()):
                dev = em_state.devices.get(target_id)
                if dev is None or dev.voice_lock.locked():
                    # Don't write 0x02 while this Dot is actively running a voice turn
                    continue
                mixed = mix_n_minus_one(tick_frames, target_id)
                if mixed is None:
                    continue
                pcm48, tp.prev_sample = upsample_16k_to_48k(mixed, tp.prev_sample)
                tp.out_buf.extend(pcm48)
                while len(tp.out_buf) >= SPK_PERIOD_BYTES:
                    chunk = bytes(tp.out_buf[:SPK_PERIOD_BYTES])
                    del tp.out_buf[:SPK_PERIOD_BYTES]
                    if not tp.stream_started:
                        dev.begin_data_stream()
                        tp.stream_started = True
                    try:
                        await dev.send_data(bytes([em_wire.SPEAKER_FRAME_TYPE]) + chunk)
                    except Exception as err:  # noqa: BLE001
                        log.debug("[%s] intercom send_data error: %s", target_id, err)
                        break


# ── Module-level singleton ───────────────────────────────────────────────────

_manager = IntercomManager()


def manager() -> IntercomManager:
    return _manager


def is_active() -> bool:
    return _manager.active


def is_participant(device_id: str) -> bool:
    return _manager.is_participant(device_id)


def feed_mic_pcm(device_id: str, pcm: bytes) -> None:
    _manager.feed_mic_pcm(device_id, pcm)


async def start(
    *,
    origin: str | None = None,
    targets: str | list[str] | None = "all",
    wait_for_origin_turn: bool = False,
) -> dict[str, Any]:
    return await _manager.start(
        origin=origin,
        targets=targets,
        wait_for_origin_turn=wait_for_origin_turn,
    )


async def drop_device(device_ref: str, *, reason: str = "dropped") -> dict[str, Any]:
    return await _manager.drop_device(device_ref, reason=reason)


async def stop(*, reason: str = "stopped") -> dict[str, Any]:
    return await _manager.stop(reason=reason)


async def on_device_disconnect(device_id: str) -> None:
    await _manager.on_device_disconnect(device_id)
