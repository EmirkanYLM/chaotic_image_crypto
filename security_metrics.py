"""Stage 4 security analysis and dynamic acceptance metrics for chaotic image encryption.

Run from the ``work`` directory with::

    python -m chaotic_image_crypto.security_metrics

All thresholds, sample counts, and perturbation settings come from
:class:`chaotic_image_crypto.config.CryptoConfig` and
:class:`chaotic_image_crypto.config.ValidationConfig`.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from statistics import NormalDist
import time
from typing import Any

import numpy as np

from .chaos_maps import arnold_cat_map, cat_map_matrix_power
from .config import (
    CryptoConfig,
    DEFAULT_CONFIG,
    DEFAULT_VALIDATION_CONFIG,
    ValidationConfig,
)
from .cryptosystem import (
    CipherPacket,
    _ROTL_TABLES,
    _bwd_diffuse_pass,
    _fwd_diffuse_pass,
    _generate_pass_streams,
    _normalize_image,
    decrypt_image,
    decrypt_packet_unauthenticated,
    derive_keys,
    encrypt_image,
)

_NORMAL_DIST = NormalDist(mu=0.0, sigma=1.0)


def _cipher_to_hwc(packet: CipherPacket) -> np.ndarray:
    return np.frombuffer(packet.cipher_data, dtype=np.uint8).reshape(
        packet.side, packet.side, packet.channels,
    )


def compute_mse_psnr(original: np.ndarray, reconstructed: np.ndarray) -> dict[str, Any]:
    """Compute MSE, PSNR (dB), and exact pixel equality between two uint8 images."""
    a = np.asarray(original)
    b = np.asarray(reconstructed)
    if a.shape != b.shape:
        raise ValueError(f"image shapes must match: {a.shape} != {b.shape}")
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    exact = bool(np.array_equal(a, b))
    return {
        "mse": mse,
        "psnr_db": psnr,
        "exact_match": exact,
        "passed": exact and mse == 0.0 and math.isinf(psnr),
    }


def _gaussian_kernel_1d(window_size: int, sigma: float) -> np.ndarray:
    radius = window_size // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / np.sum(kernel)


def _separable_gaussian_valid(plane: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Valid-mode 2D separable Gaussian convolution in pure NumPy."""
    w = kernel.size
    horiz = np.lib.stride_tricks.sliding_window_view(plane, w, axis=1)
    tmp = np.tensordot(horiz, kernel, axes=([-1], [0]))
    vert = np.lib.stride_tricks.sliding_window_view(tmp, w, axis=0)
    return np.tensordot(vert, kernel, axes=([-1], [0]))


def _ssim_2d(
    plane1: np.ndarray,
    plane2: np.ndarray,
    window_size: int,
    sigma: float,
    k1: float,
    k2: float,
) -> float:
    x = plane1.astype(np.float64)
    y = plane2.astype(np.float64)
    min_dim = min(x.shape[0], x.shape[1])
    win = min(window_size, min_dim if min_dim % 2 == 1 else max(1, min_dim - 1))
    c1 = (k1 * 255.0) ** 2
    c2 = (k2 * 255.0) ** 2

    if win < 3:
        mu_x = float(np.mean(x))
        mu_y = float(np.mean(y))
        var_x = float(np.var(x))
        var_y = float(np.var(y))
        cov_xy = float(np.mean((x - mu_x) * (y - mu_y)))
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
        return float(num / den) if den != 0.0 else 1.0

    kernel = _gaussian_kernel_1d(win, sigma)
    mu_x = _separable_gaussian_valid(x, kernel)
    mu_y = _separable_gaussian_valid(y, kernel)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(0.0, _separable_gaussian_valid(x * x, kernel) - mu_x2)
    sigma_y2 = np.maximum(0.0, _separable_gaussian_valid(y * y, kernel) - mu_y2)
    sigma_xy = _separable_gaussian_valid(x * y, kernel) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(num / den))


def compute_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
) -> float:
    """Compute Wang et al. (2004) SSIM in pure NumPy for grayscale or RGB uint8 images."""
    a = np.asarray(img1)
    b = np.asarray(img2)
    if a.shape != b.shape:
        raise ValueError(f"image shapes must match: {a.shape} != {b.shape}")
    if a.ndim == 2:
        return _ssim_2d(
            a, b, validation.ssim_window_size, validation.ssim_sigma,
            validation.ssim_k1, validation.ssim_k2,
        )
    if a.ndim == 3:
        scores = [
            _ssim_2d(
                a[:, :, ch], b[:, :, ch], validation.ssim_window_size,
                validation.ssim_sigma, validation.ssim_k1, validation.ssim_k2,
            )
            for ch in range(a.shape[2])
        ]
        return float(np.mean(scores))
    raise ValueError("SSIM expects a 2D grayscale or 3D HWC image")


def shannon_entropy(data: np.ndarray) -> float:
    """Compute 8-bit Shannon entropy H (in bits) of a uint8 array."""
    arr = np.asarray(data, dtype=np.uint8).reshape(-1)
    if arr.size == 0:
        return 0.0
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0].astype(np.float64) / float(arr.size)
    return float(-np.sum(probs * np.log2(probs)))


def entropy_analysis(
    cipher_hwc: np.ndarray,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
) -> dict[str, Any]:
    """Compute per-channel and joint Shannon entropy and evaluate against thresholds."""
    arr = np.asarray(cipher_hwc, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    channels = arr.shape[2]
    names = ("gray",) if channels == 1 else ("R", "G", "B")
    per_channel = {
        name: shannon_entropy(arr[:, :, idx]) for idx, name in enumerate(names)
    }
    joint = shannon_entropy(arr)
    min_ch = min(per_channel.values())
    meets_target = bool(min_ch >= validation.entropy_target and joint >= validation.entropy_target)
    passed = bool(min_ch >= validation.entropy_min and joint >= validation.entropy_min)
    return {
        "per_channel": per_channel,
        "joint": joint,
        "min_channel": min_ch,
        "target": validation.entropy_target,
        "lower_bound": validation.entropy_min,
        "meets_target": meets_target,
        "passed": passed,
    }


def local_shannon_entropy(
    image: np.ndarray,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
) -> dict[str, Any]:
    """Wu et al. (2013) Local Shannon Entropy over k non-overlapping T_B-pixel blocks."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    height, width, channels = arr.shape
    k = validation.local_entropy_blocks
    tb = validation.local_entropy_block_pixels
    block_side = int(math.isqrt(tb))
    names = ("gray",) if channels == 1 else ("R", "G", "B")

    rows_avail = height // block_side if block_side > 0 else 0
    cols_avail = width // block_side if block_side > 0 else 0
    use_grid = (block_side * block_side == tb) and (rows_avail * cols_avail >= k)
    total_pixels = height * width

    if not use_grid and total_pixels < k * tb:
        return {
            "applicable": False,
            "reason": f"image plane ({height}x{width}={total_pixels} px) smaller than k*T_B={k * tb}",
            "k_blocks": k,
            "block_pixels": tb,
            "alpha": validation.local_entropy_alpha,
            "lower_bound": validation.local_entropy_lower,
            "upper_bound": validation.local_entropy_upper,
            "per_channel": {},
            "passed": True,
        }

    rng = np.random.default_rng(validation.random_seed)
    per_channel: dict[str, float] = {}
    per_channel_std: dict[str, float] = {}
    channel_passed: dict[str, bool] = {}

    for ch_idx, ch_name in enumerate(names):
        plane = arr[:, :, ch_idx]
        block_entropies: list[float] = []
        if use_grid:
            total_blocks = rows_avail * cols_avail
            chosen = rng.choice(total_blocks, size=k, replace=False)
            for b_id in chosen:
                br = (int(b_id) // cols_avail) * block_side
                bc = (int(b_id) % cols_avail) * block_side
                block = plane[br:br + block_side, bc:bc + block_side]
                block_entropies.append(shannon_entropy(block))
        else:
            perm = rng.choice(total_pixels, size=k * tb, replace=False)
            flat = plane.reshape(-1)
            for b_i in range(k):
                block = flat[perm[b_i * tb:(b_i + 1) * tb]]
                block_entropies.append(shannon_entropy(block))

        mean_h = float(np.mean(block_entropies))
        per_channel[ch_name] = mean_h
        per_channel_std[ch_name] = float(np.std(block_entropies))
        channel_passed[ch_name] = bool(
            validation.local_entropy_lower <= mean_h <= validation.local_entropy_upper
        )

    return {
        "applicable": True,
        "k_blocks": k,
        "block_pixels": tb,
        "alpha": validation.local_entropy_alpha,
        "lower_bound": validation.local_entropy_lower,
        "upper_bound": validation.local_entropy_upper,
        "per_channel": per_channel,
        "per_channel_block_std": per_channel_std,
        "mean": float(np.mean(list(per_channel.values()))),
        "channel_passed": channel_passed,
        "passed": all(channel_passed.values()),
    }


def uniform_image_stress_test(
    shape: tuple[int, ...],
    user_key: bytes,
    *,
    cfg: CryptoConfig = DEFAULT_CONFIG,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
    npcr_trials: int = 20,
) -> dict[str, Any]:
    """Evaluate all-black (zeros) and all-white (255s) images against CPA/statistical degeneration."""
    rng = np.random.default_rng(validation.random_seed)
    val_npcr = replace(validation, npcr_trials=npcr_trials)
    cases: dict[str, Any] = {}
    all_passed = True

    for name, fill_value in (("all_black", 0), ("all_white", 255)):
        img = np.full(shape, fill_value, dtype=np.uint8)
        nonce = rng.bytes(cfg.nonce_bytes)
        pkt = encrypt_image(img, user_key, nonce=nonce, cfg=cfg)
        dec = decrypt_image(pkt, user_key, cfg=cfg)
        cipher_hwc = _cipher_to_hwc(pkt)

        lossless = compute_mse_psnr(img, dec)
        glob_ent = entropy_analysis(cipher_hwc, validation)
        loc_ent = local_shannon_entropy(cipher_hwc, validation)
        corr = neighbor_pixel_correlation(cipher_hwc, validation)
        diff = npcr_uaci_analysis(img, user_key, nonce, cfg, val_npcr)

        case_passed = bool(
            lossless["passed"]
            and glob_ent["passed"]
            and (loc_ent["passed"] if loc_ent["applicable"] else True)
            and corr["passed"]
            and diff["passed"]
        )
        all_passed = all_passed and case_passed
        cases[name] = {
            "fill_value": fill_value,
            "shape": list(shape),
            "lossless_recovery": lossless,
            "cipher_entropy": glob_ent,
            "local_shannon_entropy": loc_ent,
            "cipher_correlation": corr,
            "npcr_uaci": diff,
            "passed": case_passed,
        }

    return {"shape": list(shape), "cases": cases, "passed": all_passed}


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xf = x.astype(np.float64)
    yf = y.astype(np.float64)
    dx = xf - np.mean(xf)
    dy = yf - np.mean(yf)
    denom = float(math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy))))
    if denom == 0.0:
        return 0.0
    return float(np.sum(dx * dy) / denom)


def neighbor_pixel_correlation(
    image: np.ndarray,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
) -> dict[str, Any]:
    """Compute horizontal, vertical, and diagonal neighbor Pearson correlation."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    height, width, channels = arr.shape
    if height < 2 or width < 2:
        raise ValueError("correlation requires image dimensions of at least 2x2")

    names = ("gray",) if channels == 1 else ("R", "G", "B")
    directions = {
        "horizontal": (
            lambda p: (p[:, :-1].reshape(-1), p[:, 1:].reshape(-1))
        ),
        "vertical": (
            lambda p: (p[:-1, :].reshape(-1), p[1:, :].reshape(-1))
        ),
        "diagonal": (
            lambda p: (p[:-1, :-1].reshape(-1), p[1:, 1:].reshape(-1))
        ),
    }

    rng = np.random.default_rng(validation.random_seed)
    results: dict[str, Any] = {}
    all_passed = True
    max_abs = 0.0

    for dir_name, extractor in directions.items():
        per_ch: dict[str, float] = {}
        pair_count = 0
        for ch_idx, ch_name in enumerate(names):
            xs, ys = extractor(arr[:, :, ch_idx])
            total = xs.size
            if validation.corr_sample_pairs is not None and total > validation.corr_sample_pairs:
                chosen = rng.choice(total, size=validation.corr_sample_pairs, replace=False)
                xs = xs[chosen]
                ys = ys[chosen]
            pair_count = int(xs.size)
            r_val = _pearson_r(xs, ys)
            per_ch[ch_name] = r_val
            max_abs = max(max_abs, abs(r_val))

        sigma = 1.0 / math.sqrt(pair_count)
        threshold = validation.corr_sigma_limit * sigma
        dir_max_abs = max(abs(v) for v in per_ch.values())
        dir_passed = bool(dir_max_abs < threshold)
        all_passed = all_passed and dir_passed
        results[dir_name] = {
            "per_channel": per_ch,
            "max_abs": dir_max_abs,
            "pair_count": pair_count,
            "sigma": sigma,
            "threshold": threshold,
            "passed": dir_passed,
        }

    return {
        "sample_mode": "all" if validation.corr_sample_pairs is None else f"sampled({validation.corr_sample_pairs})",
        "sigma_limit": validation.corr_sigma_limit,
        "directions": results,
        "max_abs_correlation": max_abs,
        "passed": all_passed,
    }


def wu_critical_thresholds(
    pixel_count: int,
    alpha: float = 0.05,
    max_intensity: int = 255,
) -> dict[str, float]:
    """Dynamic Wu et al. (2011) NPCR and UACI critical thresholds for ``pixel_count`` pixels."""
    if pixel_count < 1:
        raise ValueError("pixel_count must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    f = float(max_intensity)
    n = float(pixel_count)

    z_npcr = _NORMAL_DIST.inv_cdf(1.0 - alpha)
    npcr_star = (f - z_npcr * math.sqrt(f / n)) / (f + 1.0)

    mu_u = (f + 2.0) / (3.0 * f + 3.0)
    var_u = ((f + 2.0) * (f * f + 2.0 * f + 3.0)) / (18.0 * ((f + 1.0) ** 2) * f * n)
    sigma_u = math.sqrt(var_u)
    z_uaci = _NORMAL_DIST.inv_cdf(1.0 - alpha / 2.0)
    uaci_lower = mu_u - z_uaci * sigma_u
    uaci_upper = mu_u + z_uaci * sigma_u

    return {
        "alpha": alpha,
        "pixel_count": int(pixel_count),
        "npcr_critical_pct": 100.0 * npcr_star,
        "uaci_mean_pct": 100.0 * mu_u,
        "uaci_lower_pct": 100.0 * uaci_lower,
        "uaci_upper_pct": 100.0 * uaci_upper,
    }


def npcr_uaci_analysis(
    image: np.ndarray,
    user_key: bytes,
    nonce: bytes,
    cfg: CryptoConfig = DEFAULT_CONFIG,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
) -> dict[str, Any]:
    """Fixed-(K_user, nonce) multi-trial single-pixel LSB NPCR and UACI evaluation.

    Reuses the exact nonce-bound keystreams, permuted base bytes, and Pass 1 prefix
    because (user_key, nonce) is held fixed, yielding ciphertexts bit-identical to
    calling :func:`encrypt_image` on each 1-LSB-modified plaintext image.
    """
    padded, orig_h, orig_w, channels = _normalize_image(image)
    side = padded.shape[0]
    schedule = derive_keys(user_key, nonce, side, channels, cfg)

    permuted = np.empty_like(padded)
    matrices: list[tuple[int, int, int, int]] = []
    for ch in range(channels):
        k_c = schedule.k_iter + ch * schedule.ch_step
        permuted[:, :, ch:ch + 1] = arnold_cat_map(
            padded[:, :, ch:ch + 1], schedule.a, schedule.b, k_c,
        )
        matrices.append(cat_map_matrix_power(schedule.a, schedule.b, k_c, side))

    perm_base = np.ascontiguousarray(permuted).tobytes()
    streams = _generate_pass_streams(schedule, len(perm_base), cfg)
    (z1a, z1b), (z2a, z2b), (z3a, z3b) = streams
    r1, r2, r3 = cfg.diffusion_rotations

    t1_base = _fwd_diffuse_pass(perm_base, z1a, z1b, schedule.c0_p1, r1)
    wrap_rot = _ROTL_TABLES[cfg.diffusion_wrap_rotation]
    t1_base_wrapped = bytearray(t1_base)
    if len(t1_base_wrapped) > 1:
        t1_base_wrapped[0] = (t1_base_wrapped[0] + wrap_rot[t1_base_wrapped[-1]]) & 0xFF
    t2_base = _fwd_diffuse_pass(t1_base_wrapped, z2a, z2b, schedule.c0_p2, r2)
    c0_bytes = _bwd_diffuse_pass(t2_base, z3a, z3b, schedule.c0_p3, r3)
    c0 = np.frombuffer(c0_bytes, dtype=np.uint8)

    rng = np.random.default_rng(validation.random_seed)
    total_orig_elements = orig_h * orig_w * channels
    trials = validation.npcr_trials
    if trials <= total_orig_elements:
        flat_choices = rng.choice(total_orig_elements, size=trials, replace=False)
    else:
        flat_choices = rng.integers(0, total_orig_elements, size=trials)

    npcr_vals = np.empty(trials, dtype=np.float64)
    uaci_vals = np.empty(trials, dtype=np.float64)
    c0_i16 = c0.astype(np.int16)

    for t_idx, choice in enumerate(flat_choices):
        val = int(choice)
        ch = val % channels
        pix = val // channels
        r = pix // orig_w
        c = pix % orig_w
        m00, m01, m10, m11 = matrices[ch]
        r_new = (m00 * r + m01 * c) % side
        c_new = (m10 * r + m11 * c) % side
        flat_idx = (r_new * side + c_new) * channels + ch

        p_mod = bytearray(perm_base)
        p_mod[flat_idx] ^= 1
        tm1 = _fwd_diffuse_pass(
            p_mod, z1a, z1b, schedule.c0_p1, r1, start=flat_idx, base_out=t1_base,
        )
        if len(tm1) > 1:
            tm1[0] = (tm1[0] + wrap_rot[tm1[-1]]) & 0xFF
        tm2 = _fwd_diffuse_pass(tm1, z2a, z2b, schedule.c0_p2, r2)
        c1_bytes = _bwd_diffuse_pass(tm2, z3a, z3b, schedule.c0_p3, r3)
        c1 = np.frombuffer(c1_bytes, dtype=np.uint8)

        npcr_vals[t_idx] = float(np.mean(c0 != c1) * 100.0)
        uaci_vals[t_idx] = float(np.mean(np.abs(c0_i16 - c1.astype(np.int16))) / 255.0 * 100.0)

    wu_spatial = wu_critical_thresholds(orig_h * orig_w, alpha=validation.npcr_alpha)
    mean_npcr = float(np.mean(npcr_vals))
    mean_uaci = float(np.mean(uaci_vals))
    npcr_passed = bool(mean_npcr >= wu_spatial["npcr_critical_pct"])
    uaci_passed = bool(wu_spatial["uaci_lower_pct"] <= mean_uaci <= wu_spatial["uaci_upper_pct"])

    trial_npcr_ok = npcr_vals >= wu_spatial["npcr_critical_pct"]
    trial_uaci_ok = (uaci_vals >= wu_spatial["uaci_lower_pct"]) & (
        uaci_vals <= wu_spatial["uaci_upper_pct"]
    )
    trial_both_ok = trial_npcr_ok & trial_uaci_ok
    uaci_center = wu_spatial["uaci_mean_pct"]
    worst_uaci_idx = int(np.argmax(np.abs(uaci_vals - uaci_center)))

    return {
        "trials": int(trials),
        "mean_npcr_pct": mean_npcr,
        "std_npcr_pct": float(np.std(npcr_vals)),
        "min_npcr_pct": float(np.min(npcr_vals)),
        "max_npcr_pct": float(np.max(npcr_vals)),
        "worst_npcr_pct": float(np.min(npcr_vals)),
        "mean_uaci_pct": mean_uaci,
        "std_uaci_pct": float(np.std(uaci_vals)),
        "min_uaci_pct": float(np.min(uaci_vals)),
        "max_uaci_pct": float(np.max(uaci_vals)),
        "worst_uaci_pct": float(uaci_vals[worst_uaci_idx]),
        "single_trial_npcr_pass_rate": float(np.mean(trial_npcr_ok)),
        "single_trial_uaci_pass_rate": float(np.mean(trial_uaci_ok)),
        "single_trial_both_pass_rate": float(np.mean(trial_both_ok)),
        "wu_thresholds": wu_spatial,
        "npcr_passed": npcr_passed,
        "uaci_passed": uaci_passed,
        "passed": npcr_passed and uaci_passed,
    }


def _perturb_valid_x0(x0: float, delta: float, cfg: CryptoConfig) -> float:
    candidate = x0 + delta
    if not (cfg.x0_min < candidate < cfg.x0_max) or abs(candidate - 0.5) < 1e-15:
        candidate = x0 - delta
    return candidate


def _perturb_valid_p(p: float, delta: float, cfg: CryptoConfig) -> float:
    candidate = p + delta
    invalid = (
        not (cfg.p_min <= candidate <= cfg.p_max)
        or any(abs(candidate - exc) < 1e-15 for exc in cfg.p_excluded)
    )
    if invalid:
        candidate = p - delta
    return candidate


def estimate_parameter_space_bits(
    side: int,
    channels: int,
    cfg: CryptoConfig = DEFAULT_CONFIG,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
) -> dict[str, float]:
    """Estimate operational parameter space size in bits at resolution ``delta``."""
    delta = validation.key_sensitivity_delta
    passes = float(cfg.diffusion_passes)
    x0_bits = passes * math.log2((cfg.x0_max - cfg.x0_min) / delta)
    p_bits = passes * math.log2((cfg.p_max - cfg.p_min) / delta)

    ab_states = max(1, side - 1) ** 2
    k_states = cfg.cat_iter_max - cfg.cat_iter_min + 1
    if channels == 3 and cfg.rgb_channel_offset is True:
        ch_states = cfg.ch_step_max - cfg.ch_step_min + 1
    else:
        ch_states = 1
    cat_bits = math.log2(float(ab_states * k_states * ch_states))
    iv_bits = float(8 * cfg.diffusion_seed_bytes)
    total_bits = x0_bits + p_bits + cat_bits + iv_bits
    return {
        "x0_bits": x0_bits,
        "p_bits": p_bits,
        "cat_map_bits": cat_bits,
        "diffusion_iv_bits": iv_bits,
        "total_parameter_space_bits": total_bits,
    }


def key_sensitivity_and_security(
    image: np.ndarray,
    user_key: bytes,
    nonce: bytes,
    cfg: CryptoConfig = DEFAULT_CONFIG,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
    user_key_entropy_bits: float | None = None,
) -> dict[str, Any]:
    """Evaluate Delta=1e-14 (x0, p) decryption sensitivity, 1-bit key avalanche, and effective security."""
    packet = encrypt_image(image, user_key, nonce=nonce, cfg=cfg)
    schedule = derive_keys(user_key, nonce, packet.side, packet.channels, cfg)
    orig = np.asarray(image, dtype=np.uint8)
    delta = validation.key_sensitivity_delta

    # Direct x0 perturbation
    x0_pert = _perturb_valid_x0(schedule.x0, delta, cfg)
    dec_x0 = decrypt_packet_unauthenticated(packet, replace(schedule, x0=x0_pert), cfg)
    x0_diff_pct = float(np.mean(dec_x0 != orig) * 100.0)
    x0_metrics = compute_mse_psnr(orig, dec_x0)

    # Direct p perturbation
    p_pert = _perturb_valid_p(schedule.p, delta, cfg)
    dec_p = decrypt_packet_unauthenticated(packet, replace(schedule, p=p_pert), cfg)
    p_diff_pct = float(np.mean(dec_p != orig) * 100.0)
    p_metrics = compute_mse_psnr(orig, dec_p)

    # 1-bit user_key flip on encryption with identical nonce
    alt_key = bytes([user_key[0] ^ 0x01]) + user_key[1:]
    alt_packet = encrypt_image(image, alt_key, nonce=nonce, cfg=cfg)
    c0 = np.frombuffer(packet.cipher_data, dtype=np.uint8)
    c1 = np.frombuffer(alt_packet.cipher_data, dtype=np.uint8)
    key_bit_flip_cipher_diff_pct = float(np.mean(c0 != c1) * 100.0)

    param_space = estimate_parameter_space_bits(packet.side, packet.channels, cfg, validation)
    key_bits = float(8 * len(user_key)) if user_key_entropy_bits is None else float(user_key_entropy_bits)
    effective_bits = min(key_bits, param_space["total_parameter_space_bits"])

    x0_passed = bool(x0_diff_pct > validation.key_sensitivity_min_diff_pct)
    p_passed = bool(p_diff_pct > validation.key_sensitivity_min_diff_pct)
    space_passed = bool(param_space["total_parameter_space_bits"] >= validation.min_key_space_bits)

    return {
        "delta": delta,
        "min_diff_pct": validation.key_sensitivity_min_diff_pct,
        "x0_perturbation": {
            "diff_pct": x0_diff_pct,
            "psnr_db": x0_metrics["psnr_db"],
            "passed": x0_passed,
        },
        "p_perturbation": {
            "diff_pct": p_diff_pct,
            "psnr_db": p_metrics["psnr_db"],
            "passed": p_passed,
        },
        "user_key_1bit_flip_cipher_diff_pct": key_bit_flip_cipher_diff_pct,
        "parameter_space": param_space,
        "user_key_entropy_bits": key_bits,
        "effective_security_bits": effective_bits,
        "min_key_space_bits": validation.min_key_space_bits,
        "passed": x0_passed and p_passed and space_passed,
    }


def _apply_salt_and_pepper(
    cipher_hwc: np.ndarray,
    rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    noisy = cipher_hwc.copy()
    total = noisy.size
    count = int(round(total * rate))
    if count <= 0:
        return noisy
    flat = noisy.reshape(-1)
    indices = rng.choice(total, size=min(count, total), replace=False)
    half = indices.size // 2
    flat[indices[:half]] = np.uint8(0)
    flat[indices[half:]] = np.uint8(255)
    return noisy


def _apply_center_crop(cipher_hwc: np.ndarray, area_fraction: float) -> tuple[np.ndarray, tuple[int, int]]:
    cropped = cipher_hwc.copy()
    side = cropped.shape[0]
    crop_side = max(1, int(round(side * math.sqrt(area_fraction))))
    start = (side - crop_side) // 2
    cropped[start:start + crop_side, start:start + crop_side, :] = np.uint8(0)
    return cropped, (crop_side, crop_side)


def _check_hmac_rejects(tampered_packet: CipherPacket, user_key: bytes, cfg: CryptoConfig) -> bool:
    try:
        decrypt_image(tampered_packet, user_key, cfg)
    except ValueError:
        return True
    return False


def robustness_analysis(
    image: np.ndarray,
    user_key: bytes,
    nonce: bytes,
    cfg: CryptoConfig = DEFAULT_CONFIG,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
) -> dict[str, Any]:
    """Measure decryption PSNR/SSIM under 1%/5% Salt & Pepper noise and 1/16 center crop."""
    packet = encrypt_image(image, user_key, nonce=nonce, cfg=cfg)
    schedule = derive_keys(user_key, nonce, packet.side, packet.channels, cfg)
    cipher_hwc = _cipher_to_hwc(packet)
    orig = np.asarray(image, dtype=np.uint8)
    rng = np.random.default_rng(validation.random_seed)

    # 1. Salt & Pepper (low rate, default 1%)
    sp_low_hwc = _apply_salt_and_pepper(cipher_hwc, validation.noise_rate_low, rng)
    pkt_sp_low = replace(packet, cipher_data=sp_low_hwc.tobytes())
    dec_sp_low = decrypt_packet_unauthenticated(pkt_sp_low, schedule, cfg)
    sp_low_err = compute_mse_psnr(orig, dec_sp_low)
    sp_low_ssim = compute_ssim(orig, dec_sp_low, validation)
    sp_low_passed = bool(sp_low_err["psnr_db"] >= validation.robustness_noise_low_min_psnr)

    # 2. Salt & Pepper (high rate, default 5%, experimental reporting)
    sp_high_hwc = _apply_salt_and_pepper(cipher_hwc, validation.noise_rate_high, rng)
    pkt_sp_high = replace(packet, cipher_data=sp_high_hwc.tobytes())
    dec_sp_high = decrypt_packet_unauthenticated(pkt_sp_high, schedule, cfg)
    sp_high_err = compute_mse_psnr(orig, dec_sp_high)
    sp_high_ssim = compute_ssim(orig, dec_sp_high, validation)

    # 3. Center crop (default 1/16 area zeroed)
    crop_hwc, crop_box = _apply_center_crop(cipher_hwc, validation.crop_area_fraction)
    pkt_crop = replace(packet, cipher_data=crop_hwc.tobytes())
    dec_crop = decrypt_packet_unauthenticated(pkt_crop, schedule, cfg)
    crop_err = compute_mse_psnr(orig, dec_crop)
    crop_ssim = compute_ssim(orig, dec_crop, validation)
    crop_passed = bool(crop_err["psnr_db"] >= validation.robustness_crop_min_psnr)

    return {
        "salt_and_pepper_low": {
            "rate": validation.noise_rate_low,
            "mse": sp_low_err["mse"],
            "psnr_db": sp_low_err["psnr_db"],
            "ssim": sp_low_ssim,
            "min_psnr_db": validation.robustness_noise_low_min_psnr,
            "hmac_rejected": _check_hmac_rejects(pkt_sp_low, user_key, cfg),
            "passed": sp_low_passed,
        },
        "salt_and_pepper_high": {
            "rate": validation.noise_rate_high,
            "mse": sp_high_err["mse"],
            "psnr_db": sp_high_err["psnr_db"],
            "ssim": sp_high_ssim,
            "hmac_rejected": _check_hmac_rejects(pkt_sp_high, user_key, cfg),
            "experimental_only": True,
        },
        "center_crop": {
            "area_fraction": validation.crop_area_fraction,
            "crop_box": list(crop_box),
            "mse": crop_err["mse"],
            "psnr_db": crop_err["psnr_db"],
            "ssim": crop_ssim,
            "min_psnr_db": validation.robustness_crop_min_psnr,
            "hmac_rejected": _check_hmac_rejects(pkt_crop, user_key, cfg),
            "passed": crop_passed,
        },
        "passed": sp_low_passed and crop_passed,
    }


def timing_benchmark(
    image: np.ndarray,
    user_key: bytes,
    nonce: bytes,
    cfg: CryptoConfig = DEFAULT_CONFIG,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
) -> dict[str, Any]:
    """Measure encryption and decryption runtimes in milliseconds."""
    enc_times: list[float] = []
    dec_times: list[float] = []
    packet: CipherPacket | None = None
    for _ in range(validation.timing_runs):
        t0 = time.perf_counter()
        packet = encrypt_image(image, user_key, nonce=nonce, cfg=cfg)
        t1 = time.perf_counter()
        _ = decrypt_image(packet, user_key, cfg)
        t2 = time.perf_counter()
        enc_times.append((t1 - t0) * 1000.0)
        dec_times.append((t2 - t1) * 1000.0)

    assert packet is not None
    total_bytes = packet.side * packet.side * packet.channels
    mean_enc_ms = float(np.mean(enc_times))
    mean_dec_ms = float(np.mean(dec_times))
    return {
        "runs": validation.timing_runs,
        "encrypt_ms": {
            "mean": mean_enc_ms,
            "min": float(np.min(enc_times)),
            "max": float(np.max(enc_times)),
        },
        "decrypt_ms": {
            "mean": mean_dec_ms,
            "min": float(np.min(dec_times)),
            "max": float(np.max(dec_times)),
        },
        "encrypt_mb_per_sec": (total_bytes / (1024.0 * 1024.0)) / (mean_enc_ms / 1000.0),
        "decrypt_mb_per_sec": (total_bytes / (1024.0 * 1024.0)) / (mean_dec_ms / 1000.0),
    }


def evaluate_image_security(
    image: np.ndarray,
    user_key: bytes,
    *,
    nonce: bytes | None = None,
    cfg: CryptoConfig = DEFAULT_CONFIG,
    validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG,
    label: str = "image",
    user_key_entropy_bits: float | None = None,
) -> dict[str, Any]:
    """Run the full Stage 4 security evaluation matrix on a single grayscale or RGB image."""
    orig = np.asarray(image, dtype=np.uint8)
    if nonce is None:
        rng = np.random.default_rng(validation.random_seed)
        nonce = rng.bytes(cfg.nonce_bytes)

    packet = encrypt_image(orig, user_key, nonce=nonce, cfg=cfg)
    decrypted = decrypt_image(packet, user_key, cfg)
    cipher_hwc = _cipher_to_hwc(packet)

    lossless = compute_mse_psnr(orig, decrypted)
    plain_entropy = entropy_analysis(orig, validation)
    cipher_entropy = entropy_analysis(cipher_hwc, validation)
    local_ent = local_shannon_entropy(cipher_hwc, validation)
    plain_corr = neighbor_pixel_correlation(orig, validation)
    cipher_corr = neighbor_pixel_correlation(cipher_hwc, validation)
    npcr_uaci = npcr_uaci_analysis(orig, user_key, nonce, cfg, validation)
    key_sens = key_sensitivity_and_security(
        orig, user_key, nonce, cfg, validation,
        user_key_entropy_bits=user_key_entropy_bits,
    )
    robustness = robustness_analysis(orig, user_key, nonce, cfg, validation)
    timing = timing_benchmark(orig, user_key, nonce, cfg, validation)

    all_passed = bool(
        lossless["passed"]
        and cipher_entropy["passed"]
        and (local_ent["passed"] if local_ent["applicable"] else True)
        and cipher_corr["passed"]
        and npcr_uaci["passed"]
        and key_sens["passed"]
        and robustness["passed"]
    )

    return {
        "label": label,
        "shape": list(orig.shape),
        "padded_side": packet.side,
        "channels": packet.channels,
        "seed": validation.random_seed,
        "lossless_recovery": lossless,
        "entropy": {
            "plain_joint": plain_entropy["joint"],
            "plain_per_channel": plain_entropy["per_channel"],
            "cipher": cipher_entropy,
            "local_shannon": local_ent,
        },
        "correlation": {
            "plain_max_abs": plain_corr["max_abs_correlation"],
            "plain_directions": {
                k: v["per_channel"] for k, v in plain_corr["directions"].items()
            },
            "cipher": cipher_corr,
        },
        "npcr_uaci": npcr_uaci,
        "key_sensitivity_and_security": key_sens,
        "robustness": robustness,
        "timing": timing,
        "all_passed": all_passed,
    }


def make_synthetic_test_images(
    size: int = 512,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic structured 512x512 grayscale and RGB uint8 test images."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    yn = y / float(max(1, size - 1))
    xn = x / float(max(1, size - 1))

    # Smooth natural-like gradient + low-frequency waves + geometric disk (high neighbor corr)
    disk = ((xn - 0.5) ** 2 + (yn - 0.5) ** 2) < 0.08
    base = (
        128.0
        + 60.0 * np.sin(2.0 * math.pi * xn) * np.cos(2.0 * math.pi * yn)
        + 40.0 * (xn - 0.5)
        + 25.0 * (yn - 0.5)
        + 20.0 * disk.astype(np.float64)
    )
    rng = np.random.default_rng(seed)
    texture = rng.normal(0.0, 2.0, size=(size, size))
    gray = np.clip(np.rint(base + texture), 0, 255).astype(np.uint8)

    r_ch = gray
    g_ch = np.clip(
        np.rint(120.0 + 70.0 * yn + 40.0 * np.cos(3.0 * math.pi * xn) + texture),
        0, 255,
    ).astype(np.uint8)
    b_ch = np.clip(
        np.rint(210.0 - 90.0 * xn + 35.0 * np.sin(2.0 * math.pi * yn) + texture),
        0, 255,
    ).astype(np.uint8)
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)
    return gray, rgb


def _load_image_file(path: str) -> np.ndarray:
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Loading an image file from disk requires Pillow ('pip install pillow')"
        ) from exc
    with Image.open(path) as img:
        if img.mode in ("L", "RGB"):
            return np.asarray(img, dtype=np.uint8)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        if math.isnan(obj):
            return "NaN"
        if obj != 0.0 and abs(obj) < 1e-4:
            return obj
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 security analysis for the chaotic image cryptosystem.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional image file path (e.g., proje.jpg). Defaults to synthetic 512x512 gray + RGB.",
    )
    parser.add_argument("--size", type=int, default=512, help="Synthetic test image size (default: 512).")
    parser.add_argument("--trials", type=int, default=None, help="Override ValidationConfig.npcr_trials.")
    parser.add_argument(
        "--corr-pairs",
        type=int,
        default=None,
        help="Override ValidationConfig.corr_sample_pairs (omit for all pairs).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override ValidationConfig.random_seed.")
    parser.add_argument(
        "--include-uniform",
        action="store_true",
        help="Also run all-black and all-white uniform image stress tests.",
    )
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args(argv)

    validation = DEFAULT_VALIDATION_CONFIG
    if args.trials is not None:
        validation = replace(validation, npcr_trials=args.trials)
    if args.corr_pairs is not None:
        validation = replace(validation, corr_sample_pairs=args.corr_pairs)
    if args.seed is not None:
        validation = replace(validation, random_seed=args.seed)

    rng = np.random.default_rng(validation.random_seed)
    user_key = rng.bytes(32)
    nonce = rng.bytes(DEFAULT_CONFIG.nonce_bytes)

    reports: list[dict[str, Any]] = []
    if args.image is not None:
        img = _load_image_file(args.image)
        reports.append(
            evaluate_image_security(
                img, user_key, nonce=nonce, cfg=DEFAULT_CONFIG,
                validation=validation, label=args.image,
            )
        )
    else:
        gray, rgb = make_synthetic_test_images(args.size, validation.random_seed)
        reports.append(
            evaluate_image_security(
                gray, user_key, nonce=nonce, cfg=DEFAULT_CONFIG,
                validation=validation, label=f"synthetic_{args.size}x{args.size}_gray",
            )
        )
        reports.append(
            evaluate_image_security(
                rgb, user_key, nonce=nonce, cfg=DEFAULT_CONFIG,
                validation=validation, label=f"synthetic_{args.size}x{args.size}_rgb",
            )
        )

    output_data: dict[str, Any] = {"reports": reports}
    if args.include_uniform:
        output_data["uniform_stress"] = {
            "gray": uniform_image_stress_test(
                (args.size, args.size), user_key, cfg=DEFAULT_CONFIG, validation=validation,
            ),
            "rgb": uniform_image_stress_test(
                (args.size, args.size, 3), user_key, cfg=DEFAULT_CONFIG, validation=validation,
            ),
        }

    payload = _sanitize_json(output_data)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
