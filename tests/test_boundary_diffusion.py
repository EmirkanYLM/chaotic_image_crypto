"""Boundary-position diffusion stress test: first 16 and last 16 permuted positions."""

from __future__ import annotations

import math
import unittest

import numpy as np

from chaotic_image_crypto import CryptoConfig, DEFAULT_CONFIG
from chaotic_image_crypto.cryptosystem import (
    _ROTL_TABLES,
    _bwd_diffuse_pass,
    _diffuse_passes,
    _fwd_diffuse_pass,
    _generate_pass_streams,
    derive_keys,
)


def run_boundary_diffusion_stress(
    *,
    side: int = 16,
    channels: int = 1,
    num_keys: int = 1024,
    edge_count: int = 16,
    seed: int = 2026,
    cfg: CryptoConfig = DEFAULT_CONFIG,
) -> dict[str, object]:
    """Flip LSB at each of the first ``edge_count`` and last ``edge_count`` permuted indices.

    Reports the single WORST NPCR and WORST UACI across all ``num_keys * 2 * edge_count``
    trials (never averaged).
    """
    length = side * side * channels
    if length < 2 * edge_count:
        raise ValueError("image length must be at least 2 * edge_count")

    positions = list(range(edge_count)) + list(range(length - edge_count, length))
    rng = np.random.default_rng(seed)
    base_plain = rng.integers(0, 256, size=length, dtype=np.uint8).tobytes()
    r1, r2, r3 = cfg.diffusion_rotations
    wrap_rot = _ROTL_TABLES[cfg.diffusion_wrap_rotation]

    worst_npcr = 101.0
    worst_npcr_info: tuple[int, int] = (-1, -1)
    worst_uaci = 101.0
    worst_uaci_dev = -1.0
    worst_uaci_info: tuple[int, int] = (-1, -1)
    collapse_count = 0

    for k_idx in range(num_keys):
        user_key = k_idx.to_bytes(8, "big") + b"-boundary-stress-key-v32"
        nonce = (k_idx + 1).to_bytes(16, "big")
        schedule = derive_keys(user_key, nonce, side, channels, cfg)
        streams = _generate_pass_streams(schedule, length, cfg)
        (z1a, z1b), (z2a, z2b), (z3a, z3b) = streams

        t1_base = _fwd_diffuse_pass(base_plain, z1a, z1b, schedule.c0_p1, r1)
        c0_bytes = _diffuse_passes(base_plain, streams, schedule, cfg)
        c0 = np.frombuffer(c0_bytes, dtype=np.uint8)
        c0_i16 = c0.astype(np.int16)

        for pos in positions:
            p_mod = bytearray(base_plain)
            p_mod[pos] ^= 1
            tm1 = _fwd_diffuse_pass(
                p_mod, z1a, z1b, schedule.c0_p1, r1, start=pos, base_out=t1_base,
            )
            if len(tm1) > 1:
                tm1[0] = (tm1[0] + wrap_rot[tm1[-1]]) & 0xFF
            tm2 = _fwd_diffuse_pass(tm1, z2a, z2b, schedule.c0_p2, r2)
            c1 = np.frombuffer(_bwd_diffuse_pass(tm2, z3a, z3b, schedule.c0_p3, r3), dtype=np.uint8)

            npcr = float(np.mean(c0 != c1) * 100.0)
            uaci = float(np.mean(np.abs(c0_i16 - c1.astype(np.int16))) / 255.0 * 100.0)
            if npcr < 90.0:
                collapse_count += 1
            if npcr < worst_npcr:
                worst_npcr = npcr
                worst_npcr_info = (k_idx, pos)
            dev = abs(uaci - 33.463542)
            if dev > worst_uaci_dev:
                worst_uaci_dev = dev
                worst_uaci = uaci
                worst_uaci_info = (k_idx, pos)

    return {
        "side": side,
        "length": length,
        "num_keys": num_keys,
        "positions_per_key": len(positions),
        "total_trials": num_keys * len(positions),
        "worst_npcr_pct": worst_npcr,
        "worst_npcr_key_pos": worst_npcr_info,
        "worst_uaci_pct": worst_uaci,
        "worst_uaci_key_pos": worst_uaci_info,
        "collapse_count_under_90pct": collapse_count,
    }


class TestBoundaryDiffusion(unittest.TestCase):
    def test_first_and_last_16_positions_over_1000_keys_no_collapse(self) -> None:
        # 16x16 (L=256) with 2048 keys x 32 boundary positions = 65,536 trials.
        # On L=256, binomial 6-sigma lower bound for ideal NPCR (99.609%) is ~96.9%.
        res = run_boundary_diffusion_stress(side=16, num_keys=2048, edge_count=16, seed=2026)
        self.assertEqual(
            res["collapse_count_under_90pct"],
            0,
            f"Diffusion collapse detected: {res}",
        )
        self.assertGreaterEqual(
            res["worst_npcr_pct"],
            95.0,
            f"Worst NPCR too low at boundary: {res}",
        )


if __name__ == "__main__":
    report = run_boundary_diffusion_stress(side=16, num_keys=4096, edge_count=16, seed=2026)
    for key, val in report.items():
        print(f"{key}: {val}")
