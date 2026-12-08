"""
Multi-wake-word VPE contract end-to-end:
  1. Real controller advertises max_active_wake_words=2 and the stock/custom catalogue.
  2. HA selects two wake words via VoiceAssistantSetConfiguration and reads them
     back synchronously with zero connection bounce.
  3. On-device wakes carrying `model` route each turn's `wake_word_phrase` to the
     matching wake word's display name so HA picks `Assistant` vs `Assistant 2`.
"""

from test_voice_turn import SPEECH, _reply, room
from harness import wait_for


def test_ha_selects_two_wake_words_and_routes_each_phrase(scenario):
    async def body(ctl):
        async with room(ctl) as (echo, ha, tts):
            cfg = await ha.client.get_voice_assistant_configuration(timeout=5.0)
            assert cfg.max_active_wake_words == 2
            avail_ids = [w.id for w in cfg.available_wake_words]
            assert "hey_jarvis_v0.1" in avail_ids
            assert "alexa_v0.1" in avail_ids

            # Pick 2 wake words from HA — applied synchronously, zero bounce.
            await ha.client.set_voice_assistant_configuration(
                active_wake_words=["hey_jarvis_v0.1", "alexa_v0.1"]
            )
            cfg2 = await ha.client.get_voice_assistant_configuration(timeout=5.0)
            assert list(cfg2.active_wake_words) == ["hey_jarvis_v0.1", "alexa_v0.1"]

            # Turn 1: primary wake word
            _, url1 = _reply(tts, "reply1.wav", seconds=0.6)
            ha.pipeline = lambda h: h.answer("lights off", "Done.", url1)
            await echo.wake(SPEECH, model="hey_jarvis_v0.1")
            await wait_for(lambda: echo.voice_eos >= 1, 20, "turn 1 reply")
            assert ha.starts[-1]["wake_word_phrase"] == "hey jarvis"

            # Turn 2: secondary wake word routes a distinct wake_word_phrase
            _, url2 = _reply(tts, "reply2.wav", seconds=0.6)
            ha.pipeline = lambda h: h.answer("who are you", "GLaDOS.", url2)
            await echo.wake(SPEECH, model="alexa_v0.1")
            await wait_for(lambda: echo.voice_eos >= 2, 20, "turn 2 reply")
            assert ha.starts[-1]["wake_word_phrase"] == "alexa"

    scenario(body)
