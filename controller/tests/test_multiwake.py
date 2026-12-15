"""Tests for VPE-style multi-wake-word selection, scoring, and HA routing."""

import em_multiwake as mw
import em_oww_assets


def test_active_models_deduplicates_and_caps_at_two():
    assert mw.active_models("hey_home.onnx", "") == ["hey_home.onnx"]
    assert mw.active_models("/data/oww_models/hey_home.onnx", "/data/oww_models/hey_glados.onnx") == [
        "/data/oww_models/hey_home.onnx",
        "/data/oww_models/hey_glados.onnx",
    ]
    # Duplicate stem collapsed even if spelled differently
    assert mw.active_models("hey_home", "/data/oww_models/hey_home.onnx") == ["hey_home"]
    assert mw.active_models("", "") == []


def test_model_entries_inherits_primary_threshold_when_secondary_zero():
    entries = mw.model_entries("/data/oww_models/hey_home.onnx", 0.65, "/data/oww_models/hey_glados.onnx", 0.0)
    assert entries == [
        ("/data/oww_models/hey_home.onnx", "hey_home", 0.65),
        ("/data/oww_models/hey_glados.onnx", "hey_glados", 0.65),
    ]
    custom = mw.model_entries("/data/oww_models/hey_home.onnx", 0.65, "/data/oww_models/hey_glados.onnx", 0.60)
    assert custom[1][2] == 0.60
    assert mw.model_entries("", 0.5) == []


def test_available_catalogue_merges_active_stock_and_custom_without_duplicates():
    cat = mw.available_catalogue(
        ["/data/oww_models/hey_home.onnx", "/data/oww_models/hey_glados.onnx"],
        em_oww_assets.STOCK_MODELS,
        [
            {"path": "/data/oww_models/hey_home.onnx"},
            {"path": "/data/oww_models/okay_home.onnx"},
            {"path": ""},
        ],
    )
    assert cat[0] == "/data/oww_models/hey_home.onnx"
    assert cat[1] == "/data/oww_models/hey_glados.onnx"
    assert "/data/oww_models/okay_home.onnx" in cat
    for stock in em_oww_assets.STOCK_MODELS:
        assert stock in cat
    assert len(cat) == 2 + len(em_oww_assets.STOCK_MODELS) + 1


def test_pick_crossing_uses_per_model_threshold_and_margin_tiebreak():
    entries = mw.model_entries("/data/oww_models/hey_home.onnx", 0.65, "/data/oww_models/hey_glados.onnx", 0.60)
    # Neither crosses
    assert mw.pick_crossing({"hey_home": 0.64, "hey_glados": 0.59}, entries) is None
    # Secondary crosses while primary misses its higher bar
    hit = mw.pick_crossing({"hey_home": 0.64, "hey_glados": 0.61}, entries)
    assert hit == ("/data/oww_models/hey_glados.onnx", "hey_glados", 0.61, 0.60)
    # Both cross: higher margin above threshold wins (+0.25 vs +0.15)
    hit2 = mw.pick_crossing({"hey_home": 0.80, "hey_glados": 0.85}, entries)
    assert hit2 == ("/data/oww_models/hey_glados.onnx", "hey_glados", 0.85, 0.60)
    # Barge bar caps effective threshold
    barge = mw.pick_crossing({"hey_home": 0.10, "hey_glados": 0.30}, entries, bar_cap=0.25)
    assert barge == ("/data/oww_models/hey_glados.onnx", "hey_glados", 0.30, 0.25)


def test_best_near_miss_picks_highest_below_threshold():
    entries = mw.model_entries("hey_home.onnx", 0.65, "hey_glados.onnx", 0.60)
    assert mw.best_near_miss({"hey_home": 0.02, "hey_glados": 0.04}, entries) is None
    assert mw.best_near_miss({"hey_home": 0.42, "hey_glados": 0.55}, entries) == ("hey_glados", 0.55, 0.60)
    # Crossed model is not a near-miss
    assert mw.best_near_miss({"hey_home": 0.42, "hey_glados": 0.75}, entries) == ("hey_home", 0.42, 0.65)


def test_resolve_ha_selection_vpe_semantics():
    avail = {
        "hey_home": "/data/oww_models/hey_home.onnx",
        "hey_glados": "/data/oww_models/hey_glados.onnx",
        "hey_jarvis_v0.1": "hey_jarvis_v0.1",
    }
    assert mw.resolve_ha_selection([], avail) == []
    assert mw.resolve_ha_selection(["hey_home"], avail) == ["/data/oww_models/hey_home.onnx"]
    assert mw.resolve_ha_selection(["hey_home", "hey_glados"], avail) == [
        "/data/oww_models/hey_home.onnx",
        "/data/oww_models/hey_glados.onnx",
    ]
    # Deduplicates repeated IDs from both HA pickers and caps at 2
    assert mw.resolve_ha_selection(["hey_home", "hey_home", "hey_glados", "hey_jarvis_v0.1"], avail) == [
        "/data/oww_models/hey_home.onnx",
        "/data/oww_models/hey_glados.onnx",
    ]
    # Unknown-only request is declined (None), never read as off ([])
    assert mw.resolve_ha_selection(["unknown_model"], avail) is None


def test_resolve_device_wake_model_and_legacy_fallback():
    assert mw.resolve_device_wake_model("hey_glados", "/data/oww_models/hey_home.onnx", "/data/oww_models/hey_glados.onnx") == "hey_glados"
    assert mw.resolve_device_wake_model(None, "/data/oww_models/hey_home.onnx", "/data/oww_models/hey_glados.onnx") == "hey_home"
    assert mw.resolve_device_wake_model("other_custom", "hey_home") == "other_custom"


def test_resolve_wake_word_phrase_fixes_barge_in_routing():
    # Normal wake turn routes by detected model
    assert mw.resolve_wake_word_phrase("wakeword-dev(0.88)", {"model": "hey_glados"}, "hey home") == "hey glados"
    # Barge-in turn has trigger_label="barge-in" — MUST still send wake_word_phrase!
    assert mw.resolve_wake_word_phrase("barge-in", {"model": "hey_glados"}, "hey home") == "hey glados"
    assert mw.resolve_wake_word_phrase("barge-in", {"model": "hey_home"}, "hey glados") == "hey home"
    # Legacy wake without wake_info falls back to primary name
    assert mw.resolve_wake_word_phrase("wakeword(0.75)", None, "hey home") == "hey home"
    # Non-wake turns (button, continuation, start_conversation) send empty string
    assert mw.resolve_wake_word_phrase("button", None, "hey home") == ""
    assert mw.resolve_wake_word_phrase("continuation", None, "hey home") == ""
    assert mw.resolve_wake_word_phrase("start_conversation", None, "hey home") == ""


def test_build_catalogue_entries_and_parse_wake_with_model():
    import em_listen
    import em_oww_metadata as meta

    pre = {"hey_home": meta.WakeWord("Hey Home", ("en",))}
    entries = mw.build_catalogue_entries(
        ["/data/oww_models/hey_home.onnx", "/data/oww_models/hey_glados.onnx"],
        ("hey_jarvis_v0.1",),
        [{"path": "/data/oww_models/okay_home.onnx"}],
        lambda raw: meta.from_metadata(raw, {}),
        pre_resolved=pre,
    )
    assert [wid for _, wid, _ in entries] == ["hey_home", "hey_glados", "hey_jarvis_v0.1", "okay_home"]
    assert entries[0][2].name == "Hey Home"
    assert entries[1][2].name == "hey glados"

    ev = em_listen.parse_wake(
        {"session": 9, "score": 0.82, "threshold": 0.60, "ageMs": 80, "model": "hey_glados"},
        10.0,
    )
    assert ev["model"] == "hey_glados"


def test_catalogue_names_and_custom_metadata_wake_phrase():
    import em_oww_metadata as meta

    cat = [
        ("/data/oww_models/hey_home.onnx", "hey_home", meta.WakeWord("Hey Home", ("en",))),
        ("/data/oww_models/hey_glados.onnx", "hey_glados", meta.WakeWord("Hey GLaDOS", ("en",))),
    ]
    names = mw.catalogue_names(
        cat,
        "hey_home",
        meta.WakeWord("Hey Home", ("en",)),
        "hey_glados",
        meta.WakeWord("Hey GLaDOS", ("en",)),
    )
    assert names == {"hey_home": "Hey Home", "hey_glados": "Hey GLaDOS"}
    # Custom metadata name matches HA's advertised option string identically
    assert mw.resolve_wake_word_phrase("wakeword-dev(0.9)", {"model": "hey_glados"}, "Hey Home", names) == "Hey GLaDOS"
    assert mw.resolve_wake_word_phrase("barge-in", {"model": "hey_glados"}, "Hey Home", names) == "Hey GLaDOS"


def test_wake_config_payload_and_apply_ha_wake_selection():
    from types import SimpleNamespace
    import em_oww_metadata as meta
    import em_wakeword

    cat = [
        ("/data/oww_models/hey_home.onnx", "hey_home", meta.WakeWord("hey home", ("en",))),
        ("/data/oww_models/hey_glados.onnx", "hey_glados", meta.WakeWord("hey glados", ("en",))),
    ]
    srv = SimpleNamespace(
        oww_catalogue=cat,
        oww_secondary_model_id="hey_glados",
        _set_wake_words=lambda x: None,
    )
    entries, active = mw.wake_config_payload(srv, "hey_home", cat[0][2], True)
    assert entries == cat
    assert active == ["hey_home", "hey_glados"]
    _, active_off = mw.wake_config_payload(srv, "hey_home", cat[0][2], False)
    assert active_off == []

    assert mw.apply_ha_wake_selection(srv, "hey_home", ["hey_home", "hey_glados"], em_wakeword.requested_on) == (
        "set",
        ["/data/oww_models/hey_home.onnx", "/data/oww_models/hey_glados.onnx"],
    )
    assert mw.apply_ha_wake_selection(srv, "hey_home", [], em_wakeword.requested_on) == ("toggle", False)
    assert mw.apply_ha_wake_selection(srv, "hey_home", ["bogus"], em_wakeword.requested_on) == ("reject", None)

    legacy_srv = SimpleNamespace(oww_catalogue=[], _set_wake_words=None)
    assert mw.apply_ha_wake_selection(legacy_srv, "hey_home", ["hey_home"], em_wakeword.requested_on) == ("toggle", True)
    assert mw.apply_ha_wake_selection(legacy_srv, "hey_home", ["other"], em_wakeword.requested_on) == ("reject", None)


def test_acquire_wake_and_barge_models_multi_model_cache(monkeypatch):
    import asyncio
    import collections
    from types import SimpleNamespace
    import em_oww_models
    import em_state
    import em_wake_model

    created = []

    class FakeModel:
        def __init__(self, wakeword_models, enable_speex_noise_suppression=False):
            self.models = list(wakeword_models)
            self.speex = enable_speex_noise_suppression
            self.resets = 0
            self.preprocessor = SimpleNamespace(raw_data_buffer=collections.deque(maxlen=160000))
            created.append(self)

        def reset(self):
            self.resets += 1

    monkeypatch.setattr(em_oww_models, "model_class", lambda: FakeModel)
    dev = SimpleNamespace(device_id="DEV_MW_CACHE")
    em_state.oww_models.pop(dev.device_id, None)
    em_state.oww_barge_models.pop(dev.device_id, None)

    async def _run():
        assert em_wake_model._normalise_models("hey_home") == ("hey_home",)
        assert em_wake_model._normalise_models(["hey_home", "", "hey_glados"]) == ("hey_home", "hey_glados")

        m1 = await em_wake_model.acquire_wake_model(dev, ["hey_home", "hey_glados"], False)
        assert m1.models == ["hey_home", "hey_glados"]
        assert m1.preprocessor.raw_data_buffer.maxlen == em_wake_model._OWW_RAW_BUFFER_KEEP

        # Same pair + speex reuses and resets the cached model
        m2 = await em_wake_model.acquire_wake_model(dev, ["hey_home", "hey_glados"], False)
        assert m2 is m1 and m1.resets == 1

        # Changing the pair rebuilds a fresh model
        m3 = await em_wake_model.acquire_wake_model(dev, ["hey_home"], False)
        assert m3 is not m1 and m3.models == ["hey_home"]

        b1 = await em_wake_model.acquire_barge_model(dev, ["hey_home", "hey_glados"])
        b2 = await em_wake_model.acquire_barge_model(dev, ["hey_home", "hey_glados"])
        assert b1 is b2 and b1.models == ["hey_home", "hey_glados"]

    try:
        asyncio.run(_run())
    finally:
        em_state.oww_models.pop(dev.device_id, None)
        em_state.oww_barge_models.pop(dev.device_id, None)


def test_register_device_server_seeds_secondary_wake_word_and_catalogue():
    """_register_device_server must populate oww_secondary_model_id and
    oww_catalogue from effective config before the ESPHome TCP port opens."""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "em_esphome.py").read_text()
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "_register_device_server"
    )
    body = ast.get_source_segment(src, fn) or ""
    assert "get_effective_device_config" in body
    assert "owwSecondaryModel" in body
    assert "server.oww_secondary_model_id" in body
    assert "server.oww_catalogue" in body




