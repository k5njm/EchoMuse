"""
em_multiwake.py — multi-wake-word selection, scoring and HA routing (VPE model)
================================================================================

Home Assistant's ESPHome integration exposes two paired selectors per satellite
(`Wake word` <-> `Assistant` and `Wake word 2` <-> `Assistant 2`) and routes
each voice turn by matching `VoiceAssistantRequest.wake_word_phrase` against
the active wake word select states.

This module holds the pure decisions for running up to MAX_ACTIVE_WAKE_WORDS
(2) concurrent openWakeWord classifiers on one Echo (either on-device via a
shared feature backbone or on the controller via one openwakeword.Model):

  - normalizing the active model list and per-model thresholds
  - building the VPE-style available catalogue (stock + custom uploaded models)
  - picking the winning crossing (and highest near-miss) across models
  - resolving HA's VoiceAssistantSetConfiguration active_wake_words list
  - deriving `wake_word_phrase` for every turn, including barge-in turns
"""

from __future__ import annotations

import em_oww_models

MAX_ACTIVE_WAKE_WORDS = 2


def active_models(primary: str | None, secondary: str | None = "") -> list[str]:
    """Return up to MAX_ACTIVE_WAKE_WORDS distinct raw model specs, primary first.

    Empty strings are dropped and a secondary whose prediction key equals the
    primary is deduplicated so openWakeWord never loads the same head twice.
    """
    out: list[str] = []
    seen: set[str] = set()
    for raw in (primary, secondary):
        name = (raw or "").strip()
        if not name:
            continue
        key = em_oww_models.prediction_key(name)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(name)
        if len(out) >= MAX_ACTIVE_WAKE_WORDS:
            break
    return out


def model_entries(
    primary: str | None,
    primary_threshold: float,
    secondary: str | None = "",
    secondary_threshold: float = 0.0,
) -> list[tuple[str, str, float]]:
    """Return [(raw_model, prediction_key, effective_threshold), ...] for active models.

    A secondary_threshold <= 0 inherits primary_threshold so a user who only
    sets a second wake word without a dedicated threshold still gets a sane bar.
    """
    models = active_models(primary, secondary)
    if not models:
        return []
    p_thr = float(primary_threshold)
    s_thr = float(secondary_threshold) if float(secondary_threshold or 0.0) > 0.0 else p_thr
    entries: list[tuple[str, str, float]] = []
    for idx, raw in enumerate(models):
        key = em_oww_models.prediction_key(raw)
        thr = p_thr if idx == 0 else s_thr
        entries.append((raw, key, thr))
    return entries


def available_catalogue(
    active: list[str],
    stock_models: tuple[str, ...],
    custom_models: list[dict] | None = None,
) -> list[str]:
    """Build the ordered, deduplicated list of raw model specs to advertise to HA.

    Active models come first, followed by stock models and any uploaded custom
    `.onnx` models so HA's `Wake word` and `Wake word 2` dropdowns can pick any
    installed wake word without bouncing the ESPHome connection.
    """
    candidates: list[str] = list(active) + list(stock_models)
    for item in (custom_models or ()):
        path = (item.get("path") or "").strip()
        if path:
            candidates.append(path)
    out: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        name = (raw or "").strip()
        if not name:
            continue
        key = em_oww_models.prediction_key(name)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(name)
    return out


def pick_crossing(
    prediction: dict,
    entries: list[tuple[str, str, float]],
    bar_cap: float | None = None,
) -> tuple[str, str, float, float] | None:
    """Pick the winning model that crossed its effective threshold on one frame.

    Returns (raw_model, pred_key, score, eff_threshold), or None if no model
    crossed. When bar_cap is set (music/alarm/playback barge bar), each model's
    effective threshold is min(model_threshold, bar_cap). Simultaneous crossings
    tie-break by largest margin above threshold, then raw score, then slot order.
    """
    best: tuple[float, float, int, str, str, float] | None = None
    for idx, (raw, key, thr) in enumerate(entries):
        score = em_oww_models.scalar_score(prediction.get(key, 0.0))
        eff = min(thr, float(bar_cap)) if bar_cap is not None else thr
        if score >= eff:
            margin = score - eff
            cand = (margin, score, -idx, raw, key, eff)
            if best is None or cand[:3] > best[:3]:
                best = cand
    if best is None:
        return None
    _, score, _, raw, key, eff = best
    return raw, key, score, eff


def best_near_miss(
    prediction: dict,
    entries: list[tuple[str, str, float]],
    bar_cap: float | None = None,
    floor: float = 0.05,
) -> tuple[str, float, float] | None:
    """Highest below-threshold score above `floor` across active models.

    Returns (pred_key, score, eff_threshold) or None.
    """
    best: tuple[float, str, float] | None = None
    for _, key, thr in entries:
        score = em_oww_models.scalar_score(prediction.get(key, 0.0))
        eff = min(thr, float(bar_cap)) if bar_cap is not None else thr
        if floor < score < eff:
            if best is None or score > best[0]:
                best = (score, key, eff)
    if best is None:
        return None
    return best[1], best[0], best[2]


def resolve_ha_selection(
    requested_ids: list[str],
    available_by_id: dict[str, str],
) -> list[str] | None:
    """Resolve HA's VoiceAssistantSetConfiguration `active_wake_words` IDs.

    - Empty list -> `[]` (turn wake word detection off).
    - Known IDs -> deduplicated list of up to MAX_ACTIVE_WAKE_WORDS raw model
      specs (preserving slot order).
    - Non-empty list with no known IDs -> `None` (decline, do not treat as off).
    """
    if not requested_ids:
        return []
    resolved: list[str] = []
    seen: set[str] = set()
    for ww_id in requested_ids:
        if ww_id in seen:
            continue
        raw = available_by_id.get(ww_id)
        if raw is None:
            continue
        seen.add(ww_id)
        resolved.append(raw)
        if len(resolved) >= MAX_ACTIVE_WAKE_WORDS:
            break
    if not resolved:
        return None
    return resolved


def resolve_device_wake_model(
    reported_model: str | None,
    primary: str,
    secondary: str = "",
) -> str:
    """Return the prediction key for a device-reported `oww_wake` message.

    Firmware with `multi_wake` includes `model` (filename stem / prediction key).
    Older firmware omits it, degrading cleanly to the configured primary model.
    """
    rep = (reported_model or "").strip()
    if rep:
        rep_key = em_oww_models.prediction_key(rep)
        for raw in active_models(primary, secondary):
            if em_oww_models.prediction_key(raw) == rep_key:
                return rep_key
        return rep_key
    return em_oww_models.prediction_key(primary)


def catalogue_names(
    catalogue: list | None,
    primary_id: str = "",
    primary_info=None,
    secondary_id: str = "",
    secondary_info=None,
) -> dict[str, str]:
    """Map prediction key -> advertised HA wake_word string."""
    names = {wid: info.name for _, wid, info in (catalogue or ()) if info is not None}
    if primary_id and primary_info is not None:
        names[primary_id] = primary_info.name
    if secondary_id and secondary_info is not None:
        names[secondary_id] = secondary_info.name
    return names


def resolve_wake_word_phrase(
    trigger_label: str,
    wake_info: dict | None,
    fallback_name: str,
    names_by_id: dict[str, str] | None = None,
) -> str:
    """Compute `VoiceAssistantRequest.wake_word_phrase` for a turn.

    Any wake-triggered turn — including barge-in turns (`trigger_label ==
    'barge-in'`) — carries `wake_info["model"]` and reports the exact advertised
    wake-word name (from ONNX metadata / catalogue, falling back to
    `display_name`) so HA routes to the matching pipeline (`Assistant` vs
    `Assistant 2`). Non-wake turns (button press, continuation,
    `start_conversation`) have `wake_info is None` and send `""`.
    """
    if wake_info and wake_info.get("model"):
        key = em_oww_models.prediction_key(str(wake_info["model"]))
        if names_by_id and key in names_by_id:
            return names_by_id[key]
        return em_oww_models.display_name(key)
    if trigger_label.startswith("wakeword"):
        return fallback_name
    return ""


def build_catalogue_entries(
    active: list[str],
    stock_models: tuple[str, ...],
    custom_models: list[dict] | None,
    resolve_info,
    pre_resolved: dict[str, object] | None = None,
) -> list[tuple[str, str, object]]:
    """Build [(raw, id, WakeWord), ...] for VoiceAssistantConfigurationResponse."""
    known = pre_resolved or {}
    out: list[tuple[str, str, object]] = []
    for raw in available_catalogue(active, stock_models, custom_models):
        wid = em_oww_models.prediction_key(raw)
        info = known.get(wid) if wid in known else resolve_info(raw)
        out.append((raw, wid, info))
    return out


def wake_config_payload(srv, primary_id: str, primary_info, enabled: bool):
    """Return (catalogue_entries, active_ids) for VoiceAssistantConfigurationResponse."""
    cat = getattr(srv, "oww_catalogue", None) if srv else None
    entries = cat or [(primary_id, primary_id, primary_info)]
    sec_id = getattr(srv, "oww_secondary_model_id", "") if srv else ""
    active = [w for w in (primary_id, sec_id) if w] if enabled else []
    return entries, active


def apply_ha_wake_selection(srv, primary_id: str, requested: list[str], fallback_requested_on):
    """Decide HA's VoiceAssistantSetConfiguration action.

    Returns (action, value):
      ("set", [raw_models]) -> update active wake words & enable
      ("toggle", bool)      -> enable/disable current wake word(s)
      ("reject", None)      -> unknown IDs; log and ignore
    """
    cat = getattr(srv, "oww_catalogue", None) if srv else None
    if cat and getattr(srv, "_set_wake_words", None) is not None:
        res = resolve_ha_selection(requested, {w: r for r, w, _ in cat})
        if res is None:
            return ("reject", None)
        return ("toggle", False) if not res else ("set", res)
    want = fallback_requested_on(requested, primary_id)
    return ("reject", None) if want is None else ("toggle", want)
