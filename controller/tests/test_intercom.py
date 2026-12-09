"""Unit tests for em_intercom pure DSP and room-resolution logic."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import em_intercom


class TestIntercomDSP(unittest.TestCase):
    def test_pcm_rms_silence_and_tone(self) -> None:
        self.assertEqual(em_intercom.pcm_rms(b""), 0.0)
        self.assertEqual(em_intercom.pcm_rms(bytes(2560)), 0.0)
        # Full-scale square wave -> RMS == 1.0 (approx 32767/32768)
        loud = np.full(1280, 16384, dtype="<i2").tobytes()
        self.assertAlmostEqual(em_intercom.pcm_rms(loud), 0.5, places=3)

    def test_mix_n_minus_one_excludes_target_and_saturates(self) -> None:
        a = np.full(16, 25000, dtype="<i2").tobytes()
        b = np.full(16, 20000, dtype="<i2").tobytes()
        c = np.full(16, -5000, dtype="<i2").tobytes()
        frames = {"A": a, "B": b, "C": c}

        # Target A gets B + C = 15000
        mix_a = em_intercom.mix_n_minus_one(frames, "A")
        self.assertIsNotNone(mix_a)
        self.assertEqual(int(mix_a[0]), 15000)

        # Target C gets A + B = 45000 -> clipped cleanly to 32767 (no wrap!)
        mix_c = em_intercom.mix_n_minus_one(frames, "C")
        self.assertIsNotNone(mix_c)
        self.assertEqual(int(mix_c[0]), 32767)

        # Solo device gets None (zero self-echo)
        self.assertIsNone(em_intercom.mix_n_minus_one({"A": a}, "A"))

    def test_upsample_16k_to_48k_continuity_and_length(self) -> None:
        ramp = np.arange(0, 1280, dtype=np.float32) * 10.0
        pcm48, last = em_intercom.upsample_16k_to_48k(ramp, prev_sample=0.0)
        self.assertEqual(len(pcm48), 1280 * 3 * 2)
        self.assertEqual(last, float(ramp[-1]))
        # Second chunk continues smoothly from `last`
        const = np.full(1280, last, dtype=np.float32)
        pcm48_2, _ = em_intercom.upsample_16k_to_48k(const, prev_sample=last)
        s2 = np.frombuffer(pcm48_2, dtype="<i2")
        self.assertEqual(int(s2[0]), int(last))

    def test_resolve_device_ids_broadcast_and_room_matching(self) -> None:
        devs = {"D1": object(), "D2": object(), "D3": object()}
        labels = {"D1": "Office", "D2": "Kitchen", "D3": "Master Bedroom"}

        self.assertEqual(
            em_intercom.resolve_device_ids("all", devs, labels, exclude_id="D1"),
            ["D2", "D3"],
        )
        self.assertEqual(
            em_intercom.resolve_device_ids(["kitchen"], devs, labels, exclude_id="D1"),
            ["D2"],
        )
        self.assertEqual(
            em_intercom.resolve_device_ids("bedroom", devs, labels, exclude_id="D1"),
            ["D3"],
        )
        self.assertEqual(
            em_intercom.resolve_device_ids("kitchen and bedroom", devs, labels, exclude_id="D1"),
            ["D2", "D3"],
        )
        self.assertEqual(
            em_intercom.resolve_device_ids("garage", devs, labels, exclude_id="D1"),
            [],
        )


if __name__ == "__main__":
    unittest.main()
