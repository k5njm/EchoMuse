"""
em_timers.py — voice-assistant timer state and alarm audio (pure logic)
========================================================================

Home Assistant owns the timer: "set a timer for one minute" is resolved by
HA's Assist intent, HA counts it down, and HA pushes state to the satellite
as VoiceAssistantTimerEventResponse events (STARTED / UPDATED / CANCELLED /
FINISHED — see esphome/vendor/api_pb2.py). The satellite's only job is to
advertise the TIMERS feature so those intents route to it, track which timers
are live, and RING when one finishes.

This module is the pure half of that, kept out of em_esphome for the same
reason as em_button / em_shadow / em_turnclock — the controller test suite
imports it without pulling in aiohttp/openwakeword:

  * TimerRegistry reduces the event stream into "is a finished timer waiting
    to be dismissed?" and reports the ring transitions (start / stop) that
    the async orchestrator in em_controller acts on.
  * DismissListen decides whether someone spoke after a wake word heard
    while a timer rings, which is what stops it by voice.

The alert audio is the bundled Home Assistant Voice PE sound
(ALARM_SOUND_FILE), decoded by em_controller — it is already 48kHz mono, the
format the device speaker plane expects, so the alert needs no firmware
support.

Dismissal of a RINGING alarm is always local, because HA discards a timer the
moment it finishes and can no longer cancel it: a dot-button tap, or the wake
word followed by anything spoken (DismissListen, below). A CANCELLED event
still dismisses too — HA sends one when a timer is cancelled while it is
still counting down — so the registry handles both. Either way the registry is
cleared and the ring stops; a safety cap bounds a ring nobody ever answers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time

# ── ESPHome VoiceAssistantTimerEvent values ─────────────────────────────────
# Mirrors the api_pb2.VoiceAssistantTimerEvent enum. Reproduced as plain ints
# so this module has no protobuf dependency and stays trivially importable by
# the test environment (numpy/scipy only). Cross-check against
# api_pb2.VoiceAssistantTimerEvent if the vendored protobufs are regenerated.
TIMER_STARTED   = 0
TIMER_UPDATED   = 1
TIMER_CANCELLED = 2
TIMER_FINISHED  = 3

# Ring transitions returned by TimerRegistry.apply().
RING_START = "start"
RING_STOP  = "stop"
RING_NONE  = "none"

# ── Alarm audio ─────────────────────────────────────────────────────────────
# The alert is the Home Assistant Voice PE timer sound (CC BY 4.0 — see
# sounds/LICENSE.md), so a finished timer sounds like the one people already
# know from HA's own hardware. It ships as 48kHz mono FLAC, which is already
# the wire format, so decoding is a straight ffmpeg call with no resample.
# em_controller decodes and caches it; this module stays free of subprocesses
# so the test suite can import it.
ALARM_SOUND_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "sounds", "timer_finished.flac"
)

# The sound IS the alert — there is no synthesised fallback. A missing or
# undecodable file is a broken build, and a build that rings with a different
# sound than every other one is harder to support than a build that says so.

# Safety cap: how long a finished timer keeps ringing if nobody dismisses it.
# HA leaves a finished timer ringing indefinitely; the room should not. 15
# minutes is Voice PE's (`delay: 15min` then disable_repeat): a timer rings for
# as long as it needs to, and one that stops early is one that can be missed
# (Wil, 2026-09-29, declining #667's shorter setting). It was 120s.
MAX_RING_S  = 900.0
# Silence the orchestrator inserts between looped bursts (seconds).
BURST_GAP_S = 0.6

# LED cue while ringing — a distinct pulse, not one of the reserved status
# colours (red=mute, orange=link, cyan=volume). Amber pulse reads as an alert
# without a legend; ttlSec is a dead-man so a controller stall self-clears the
# ring (same contract as em_scenes).
TIMER_ANIM = {
    "pattern":  "pulse",
    "colors":   [[255, 170, 0]],
    "periodMs": 500,
    "ttlSec":   5,
}

# ── Countdown ring visual progress (12-LED idle indicator) ──────────────────
# Distinct per-timer colours so single-timer mode is a steady Warm Gold
# (which transitions naturally into the flashing amber alarm pulse when it
# finishes) and multiple simultaneous timers cycle cleanly every 5s in
# contrasting colours so each timer's remaining arc can be read at a glance.
TIMER_RING_PALETTE: tuple[tuple[int, int, int], ...] = (
    (210, 120, 0),   # Timer 1 (or sole timer): Warm Gold
    (160, 45, 255),  # Timer 2: Violet
    (0, 180, 160),   # Timer 3: Teal
    (255, 80, 110),  # Timer 4+: Coral
)
MULTI_TIMER_CYCLE_S = 5.0
PAUSED_DIM_FACTOR = 0.30
FINAL_WARN_S = 10.0


@dataclass
class TimerInfo:
    """Snapshot of one HA satellite timer for local countdown rendering."""

    timer_id: str
    name: str = ""
    total_seconds: int = 0
    seconds_left: int = 0
    is_active: bool = True
    state: str = "running"  # "running" | "finished"
    updated_at: float = 0.0

    def remaining(self, now: float) -> float:
        if self.state == "finished":
            return 0.0
        if not self.is_active:
            return float(max(0, self.seconds_left))
        elapsed = max(0.0, now - self.updated_at)
        return max(0.0, float(self.seconds_left) - elapsed)


def render_timer_ring(
    timers: list[TimerInfo],
    now: float,
    num_leds: int = 12,
) -> list[dict] | None:
    """Render a 12-LED countdown progress frame for active running timers.

    Returns None when no running timers with a positive duration exist.
    Starts with all `num_leds` lit and extinguishes LEDs one-by-one clockwise
    as time elapses (`ceil(num_leds * remaining / total)` so the final LED stays
    lit until HA emits FINISHED). Paused timers dim to PAUSED_DIM_FACTOR; the
    final FINAL_WARN_S seconds gently pulse the last LED(s). When multiple
    timers are running, cycles across them every MULTI_TIMER_CYCLE_S seconds in
    distinct colours from TIMER_RING_PALETTE (ordered soonest-expiring first).
    """
    running = [t for t in timers if t.state == "running" and t.total_seconds > 0]
    if not running:
        return None
    running.sort(key=lambda t: (t.remaining(now), t.timer_id))
    slot = 0 if len(running) == 1 else int(now // MULTI_TIMER_CYCLE_S) % len(running)
    cur = running[slot]
    base_r, base_g, base_b = TIMER_RING_PALETTE[slot % len(TIMER_RING_PALETTE)]

    rem = cur.remaining(now)
    frac = max(0.0, min(1.0, rem / max(1, cur.total_seconds)))
    lit = max(1, min(num_leds, math.ceil(frac * num_leds))) if rem > 0 else 1

    if not cur.is_active:
        scale = PAUSED_DIM_FACTOR
    elif rem <= FINAL_WARN_S and (int(now * 2) % 2 == 1):
        scale = 0.40
    else:
        scale = 1.0

    r = int(round(base_r * scale))
    g = int(round(base_g * scale))
    b = int(round(base_b * scale))
    return [
        {"id": i, "r": r, "g": g, "b": b}
        if i < lit
        else {"id": i, "r": 0, "g": 0, "b": 0}
        for i in range(num_leds)
    ]


class TimerRegistry:
    """
    Per-device timer state, driven by VoiceAssistantTimerEventResponse events.

    Not thread-safe; drive it from a single asyncio task (the satellite's
    message handler). A timer is keyed by HA's timer_id and is either
    "running" or "finished"; the registry is "ringing" while any finished
    timer has not been dismissed.
    """

    def __init__(self) -> None:
        # timer_id -> TimerInfo
        self._timers: dict[str, TimerInfo] = {}

    @property
    def ringing(self) -> bool:
        return any(info.state == "finished" for info in self._timers.values())

    def apply(
        self,
        event_type: int,
        timer_id: str = "",
        *,
        name: str = "",
        total_seconds: int = 0,
        seconds_left: int = 0,
        is_active: bool = True,
        now: float | None = None,
    ) -> str:
        """
        Fold one event into the registry.

        Returns RING_START when this event begins a ring (first finished timer
        after a quiet registry), RING_STOP when it ends one (the last finished
        timer was dismissed/cancelled), or RING_NONE otherwise.
        """
        was = self.ringing
        ts = time.monotonic() if now is None else float(now)

        if event_type == TIMER_FINISHED:
            prev = self._timers.get(timer_id)
            self._timers[timer_id] = TimerInfo(
                timer_id=timer_id,
                name=name or (prev.name if prev else ""),
                total_seconds=total_seconds or (prev.total_seconds if prev else 0),
                seconds_left=0,
                is_active=False,
                state="finished",
                updated_at=ts,
            )
        elif event_type == TIMER_CANCELLED:
            # A CANCELLED for a still-running timer must NOT affect the ring,
            # and a CANCELLED for a finished one is exactly how a spoken "stop"
            # dismisses it — pop covers both.
            self._timers.pop(timer_id, None)
        elif event_type in (TIMER_STARTED, TIMER_UPDATED):
            prev = self._timers.get(timer_id)
            tot = int(total_seconds) or (prev.total_seconds if prev else 0) or int(seconds_left)
            left = int(seconds_left) if seconds_left else (tot if event_type == TIMER_STARTED else 0)
            self._timers[timer_id] = TimerInfo(
                timer_id=timer_id,
                name=name or (prev.name if prev else ""),
                total_seconds=tot,
                seconds_left=left,
                is_active=bool(is_active),
                state="running",
                updated_at=ts,
            )
        # Unknown event types are ignored (degrade to old behaviour).

        now_ringing = self.ringing
        if now_ringing and not was:
            return RING_START
        if was and not now_ringing:
            return RING_STOP
        return RING_NONE

    def clear(self) -> bool:
        """
        Drop all timers (disconnect / full reset). Returns whether it was
        ringing — so a caller can tell "I stopped an alarm" from "nothing was
        ringing".
        """
        was = self.ringing
        self._timers.clear()
        return was

    def dismiss_finished(self) -> bool:
        """
        Drop only finished (ringing) timers while keeping any still-running
        timers intact so their countdown ring resumes immediately.
        """
        was = self.ringing
        for tid in [k for k, v in self._timers.items() if v.state == "finished"]:
            self._timers.pop(tid, None)
        return was

    def running_timers(self, now: float | None = None) -> list[TimerInfo]:
        """Return running timers with positive duration, soonest-expiring first."""
        ts = time.monotonic() if now is None else float(now)
        running = [
            info for info in self._timers.values()
            if info.state == "running" and info.total_seconds > 0
        ]
        running.sort(key=lambda info: (info.remaining(ts), info.timer_id))
        return running

    def active_count(self) -> int:
        return len(self._timers)


# ── Stopping a ringing timer by voice ───────────────────────────────────────
# HA DISCARDS a timer the moment it finishes: cancelling works while one is
# counting down, but once it fires HA's timer manager no longer knows about it
# and answers "there are no timers" to a spoken stop (measured 2026-08-13).
# That is HA's design: it hands ringing to the satellite and expects the
# satellite to own dismissal, as its own Voice PE does.
#
# The rule (Wil, 2026-10-04): a wake word heard while any timer rings PAUSES
# the ring, anything spoken after it STOPS the ring, and silence lets it
# resume. Only whether someone spoke is asked, never what they said, so it
# works in every language and "<wake word>, stop timer" behaves as people
# expect from other assistants. A wake alone does not stop it: a false wake
# would then silence an alarm nobody answered.
#
# It replaced a list of English stop words matched against the transcript
# (#167). That needed a list per language (#737), and the chime garbled the
# transcript it depended on. The cost of this rule is that a command spoken
# over a ringing timer stops the timer and is not sent to Home Assistant.

# How long after the wake to wait for speech before the ring resumes.
DISMISS_LISTEN_S = 4.0
# Consecutive 80ms frames at or above the speech probability that count as
# someone speaking. Two (160ms) is shorter than any word and longer than a
# click.
DISMISS_SPEECH_FRAMES = 2
# em_speechgate's operating point for the same detector: speech measured
# 0.72-1.00 and non-speech 0.02-0.03 on our recordings.
DISMISS_SPEECH_PROB = 0.5
# The ring stops the moment speech is heard, but the listening ring stays lit
# until the person has finished, so it looks listened to rather than cut off
# (Wil, 2026-10-04). Finished is this many quiet frames in a row (400ms, a
# pause between sentences), or DISMISS_TAIL_S at the longest.
DISMISS_END_FRAMES = 5
DISMISS_TAIL_S = 4.0


class DismissListen:
    """
    Whether someone spoke in the frames after a wake word.

    Fed one speech probability per 80ms frame, in order. The first
    `preroll_frames` are ignored: they carry the tail of the wake word
    itself, which is speech and must not count as the answer.
    """

    def __init__(self, preroll_frames: int,
                 speech_frames: int = DISMISS_SPEECH_FRAMES,
                 threshold: float = DISMISS_SPEECH_PROB,
                 end_frames: int = DISMISS_END_FRAMES) -> None:
        self._skip = max(0, preroll_frames)
        self._need = max(1, speech_frames)
        self._end = max(1, end_frames)
        self._threshold = threshold
        self._run = 0
        self._quiet = 0
        self.frames = 0
        self.peak = 0.0
        self.spoke = False
        # Speech was heard and has since stopped.
        self.finished = False

    def push(self, prob: float) -> bool:
        """Take one frame's probability; returns whether speech was heard."""
        self.frames += 1
        if self.frames <= self._skip:
            return False
        if self.spoke:
            self._quiet = self._quiet + 1 if prob < self._threshold else 0
            if self._quiet >= self._end:
                self.finished = True
            return True
        self.peak = max(self.peak, prob)
        self._run = self._run + 1 if prob >= self._threshold else 0
        if self._run >= self._need:
            self.spoke = True
        return self.spoke
