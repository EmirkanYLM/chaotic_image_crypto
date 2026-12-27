"""Core regression and contract tests for chaotic_image_crypto."""

from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np

from chaotic_image_crypto import (
    CipherPacket,
    CryptoConfig,
    DEFAULT_CONFIG,
    DEFAULT_VALIDATION_CONFIG,
    compute_mse_psnr,
    decrypt_image,
    encrypt_image,
    local_shannon_entropy,
    npcr_uaci_analysis,
    uniform_image_stress_test,
)


class TestCryptosystemCore(unittest.TestCase):
    def setUp(self) -> None:
        self.key = b"0123456789abcdef0123456789abcdef"
        self.nonce = bytes(range(16))
        self.rng = np.random.default_rng(2026)

    def _assert_lossless(self, img: np.ndarray, cfg: CryptoConfig = DEFAULT_CONFIG) -> CipherPacket:
        pkt = encrypt_image(img, self.key, nonce=self.nonce, cfg=cfg)
        self.assertEqual(pkt.version, cfg.packet_version)
        dec = decrypt_image(pkt, self.key, cfg=cfg)
        self.assertEqual(dec.shape, img.shape)
        self.assertEqual(dec.dtype, np.uint8)
        metrics = compute_mse_psnr(img, dec)
        self.assertEqual(metrics["mse"], 0.0)
        self.assertTrue(math.isinf(metrics["psnr_db"]))
        self.assertTrue(metrics["exact_match"])

        # Serialized packet roundtrip
        raw = pkt.to_bytes()
        parsed = CipherPacket.from_bytes(raw, cfg=cfg)
        self.assertEqual(parsed, pkt)
        dec_raw = decrypt_image(raw, self.key, cfg=cfg)
        self.assertTrue(np.array_equal(img, dec_raw))
        return pkt

    def test_lossless_grayscale_images(self) -> None:
        for shape in ((1, 1), (2, 2), (16, 16), (64, 64)):
            img = self.rng.integers(0, 256, size=shape, dtype=np.uint8)
            self._assert_lossless(img)

        # Uniform boundary grayscale images (all-zero and all-255)
        self._assert_lossless(np.zeros((32, 32), dtype=np.uint8))
        self._assert_lossless(np.full((32, 32), 255, dtype=np.uint8))

    def test_lossless_rgb_images(self) -> None:
        for shape in ((1, 1, 3), (2, 2, 3), (16, 16, 3), (64, 64, 3)):
            img = self.rng.integers(0, 256, size=shape, dtype=np.uint8)
            self._assert_lossless(img)

        for mode in (True, False, 2):
            cfg = CryptoConfig(rgb_channel_offset=mode)
            img = self.rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            self._assert_lossless(img, cfg=cfg)

    def test_lossless_non_square_images(self) -> None:
        for shape in (
            (1, 17),
            (17, 1),
            (29, 53),
            (53, 29),
            (23, 41, 3),
            (41, 23, 3),
            (13, 64, 3),
        ):
            img = self.rng.integers(0, 256, size=shape, dtype=np.uint8)
            pkt = self._assert_lossless(img)
            self.assertEqual(pkt.orig_height, shape[0])
            self.assertEqual(pkt.orig_width, shape[1])
            self.assertEqual(pkt.side, max(shape[0], shape[1]))

    def test_corrupted_packet_rejected(self) -> None:
        img = self.rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
        raw = encrypt_image(img, self.key, nonce=self.nonce).to_bytes()

        # Truncated packet
        with self.assertRaises(ValueError):
            decrypt_image(raw[:10], self.key)

        # Altered header version byte
        bad_ver = bytearray(raw)
        bad_ver[0] ^= 0xFF
        with self.assertRaises(ValueError):
            decrypt_image(bytes(bad_ver), self.key)

        # Altered nonce byte
        bad_nonce = bytearray(raw)
        bad_nonce[5] ^= 0x01
        with self.assertRaises(ValueError):
            decrypt_image(bytes(bad_nonce), self.key)

        # Altered ciphertext payload byte
        bad_ct = bytearray(raw)
        bad_ct[len(raw) // 2] ^= 0x01
        with self.assertRaises(ValueError):
            decrypt_image(bytes(bad_ct), self.key)

        # Altered HMAC tag byte
        bad_tag = bytearray(raw)
        bad_tag[-1] ^= 0x80
        with self.assertRaises(ValueError):
            decrypt_image(bytes(bad_tag), self.key)

    def test_wrong_key_rejected(self) -> None:
        img = self.rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        pkt = encrypt_image(img, self.key, nonce=self.nonce)

        # 1-bit flipped key
        one_bit_key = bytes([self.key[0] ^ 0x01]) + self.key[1:]
        with self.assertRaises(ValueError):
            decrypt_image(pkt, one_bit_key)

        # Completely different key
        with self.assertRaises(ValueError):
            decrypt_image(pkt, b"completely-different-secret-key!")

        # Empty key
        with self.assertRaises(ValueError):
            decrypt_image(pkt, b"")

    def test_v31_packet_version_and_fast_npcr_equivalence(self) -> None:
        self.assertEqual(DEFAULT_CONFIG.packet_version, 0x04)
        img = self.rng.integers(0, 256, size=(19, 23, 3), dtype=np.uint8)
        val = replace(DEFAULT_VALIDATION_CONFIG, npcr_trials=5, random_seed=11)
        fast = npcr_uaci_analysis(img, self.key, self.nonce, DEFAULT_CONFIG, val)

        c0 = np.frombuffer(
            encrypt_image(img, self.key, nonce=self.nonce).cipher_data, dtype=np.uint8,
        )
        choices = np.random.default_rng(11).choice(19 * 23 * 3, size=5, replace=False)
        naive_npcrs, naive_uacis = [], []
        for choice in choices:
            v = int(choice)
            ch = v % 3
            pix = v // 3
            r, c = pix // 23, pix % 23
            mod = img.copy()
            mod[r, c, ch] ^= np.uint8(1)
            c1 = np.frombuffer(
                encrypt_image(mod, self.key, nonce=self.nonce).cipher_data, dtype=np.uint8,
            )
            naive_npcrs.append(float(np.mean(c0 != c1) * 100.0))
            naive_uacis.append(
                float(np.mean(np.abs(c0.astype(np.int16) - c1.astype(np.int16))) / 255.0 * 100.0)
            )
        self.assertAlmostEqual(fast["mean_npcr_pct"], float(np.mean(naive_npcrs)), places=12)
        self.assertAlmostEqual(fast["mean_uaci_pct"], float(np.mean(naive_uacis)), places=12)

    def test_local_shannon_entropy_and_uniform_stress(self) -> None:
        # Small image marks local Shannon entropy as not applicable cleanly
        small = np.zeros((32, 32), dtype=np.uint8)
        res_small = local_shannon_entropy(small)
        self.assertFalse(res_small["applicable"])

        # Uniform 512x512 constant image fails local Shannon entropy (entropy == 0)
        const_512 = np.zeros((512, 512), dtype=np.uint8)
        res_const = local_shannon_entropy(const_512)
        self.assertTrue(res_const["applicable"])
        self.assertFalse(res_const["passed"])
        self.assertAlmostEqual(res_const["per_channel"]["gray"], 0.0, places=9)

        # Uniform stress test on 64x64 verifies lossless recovery on all-black and all-white
        val = replace(DEFAULT_VALIDATION_CONFIG, random_seed=42)
        stress = uniform_image_stress_test((64, 64), self.key, validation=val, npcr_trials=3)
        self.assertTrue(stress["cases"]["all_black"]["lossless_recovery"]["passed"])
        self.assertTrue(stress["cases"]["all_white"]["lossless_recovery"]["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
