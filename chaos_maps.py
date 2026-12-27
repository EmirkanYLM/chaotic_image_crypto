"""Chaotic sequence and integer permutation primitives for the cipher pipeline."""

from __future__ import annotations

import math

import numpy as np

from .config import CryptoConfig, DEFAULT_CONFIG

try:
    from numba import njit as _numba_njit  # type: ignore[import-not-found]
except ImportError:
    _numba_njit = None


def _njit_deterministic(func):
    """Compile with Numba (fastmath=False) when available; otherwise keep pure Python."""
    if _numba_njit is not None:
        return _numba_njit(fastmath=False)(func)
    return func


def _mat_mul_mod(
    m1: tuple[int, int, int, int],
    m2: tuple[int, int, int, int],
    mod: int,
) -> tuple[int, int, int, int]:
    a00, a01, a10, a11 = m1
    b00, b01, b10, b11 = m2
    return (
        (a00 * b00 + a01 * b10) % mod,
        (a00 * b01 + a01 * b11) % mod,
        (a10 * b00 + a11 * b10) % mod,
        (a10 * b01 + a11 * b11) % mod,
    )


def cat_map_matrix_power(a: int, b: int, iterations: int, side: int) -> tuple[int, int, int, int]:
    """Compute M_k = A^iterations mod side for A = [[1, a], [b, a*b + 1]]."""
    if side < 1:
        raise ValueError("side must be positive")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    if side == 1:
        return (0, 0, 0, 0)
    a_mod = int(a) % side
    b_mod = int(b) % side
    base = (1 % side, a_mod, b_mod, (a_mod * b_mod + 1) % side)
    result = (1 % side, 0, 0, 1 % side)
    exp = int(iterations)
    while exp > 0:
        if exp & 1:
            result = _mat_mul_mod(result, base, side)
        base = _mat_mul_mod(base, base, side)
        exp >>= 1
    return result


def cat_map_is_identity(matrix: tuple[int, int, int, int], side: int) -> bool:
    """Return True iff M_k == I (mod side)."""
    if side <= 1:
        return True
    m00, m01, m10, m11 = matrix
    return (m00 % side == 1) and (m01 % side == 0) and (m10 % side == 0) and (m11 % side == 1)


def cat_map_fixed_point_count(matrix: tuple[int, int, int, int], side: int) -> int:
    """Exact number of fixed points of M_k on (Z / side Z)^2 via 2x2 Smith Normal Form."""
    if side < 1:
        raise ValueError("side must be positive")
    if side == 1:
        return 1
    m00, m01, m10, m11 = matrix
    b00 = (m00 - 1) % side
    b01 = m01 % side
    b10 = m10 % side
    b11 = (m11 - 1) % side
    s1 = math.gcd(b00, b01, b10, b11)
    if s1 == 0:
        return side * side
    det = abs(b00 * b11 - b01 * b10)
    s2 = det // s1
    return math.gcd(s1, side) * math.gcd(s2, side)


def cat_map_fixed_point_ratio(a: int, b: int, iterations: int, side: int) -> float:
    """Return the fraction of coordinates fixed by A^iterations mod side."""
    matrix = cat_map_matrix_power(a, b, iterations, side)
    return cat_map_fixed_point_count(matrix, side) / float(side * side)


def arnold_cat_map(image: np.ndarray, a: int, b: int, iterations: int) -> np.ndarray:
    """Apply the forward integer Arnold map to a square HWC uint8 image."""
    if image.ndim != 3 or image.shape[0] != image.shape[1]:
        raise ValueError("Cat Map input must be square HWC")
    if image.dtype != np.uint8:
        raise TypeError("image must use uint8")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    side = image.shape[0]
    if side < 2 or iterations == 0:
        return image.copy()
    m00, m01, m10, m11 = cat_map_matrix_power(a, b, iterations, side)
    idx = np.arange(side, dtype=np.int64)
    rows = idx[:, None]
    cols = idx[None, :]
    new_rows = (m00 * rows + m01 * cols) % side
    new_cols = (m10 * rows + m11 * cols) % side
    moved = np.empty_like(image)
    moved[new_rows, new_cols, :] = image
    return moved


def inv_arnold_cat_map(image: np.ndarray, a: int, b: int, iterations: int) -> np.ndarray:
    """Undo the forward integer Arnold map on a square HWC uint8 image."""
    if image.ndim != 3 or image.shape[0] != image.shape[1]:
        raise ValueError("Cat Map input must be square HWC")
    if image.dtype != np.uint8:
        raise TypeError("image must use uint8")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    side = image.shape[0]
    if side < 2 or iterations == 0:
        return image.copy()
    m00, m01, m10, m11 = cat_map_matrix_power(a, b, iterations, side)
    idx = np.arange(side, dtype=np.int64)
    rows = idx[:, None]
    cols = idx[None, :]
    mapped_rows = (m00 * rows + m01 * cols) % side
    mapped_cols = (m10 * rows + m11 * cols) % side
    return image[mapped_rows, mapped_cols, :].copy()


def _validate_pwlcm_args(x0: float, p: float, length: int, cfg: CryptoConfig) -> None:
    if not (0.0 < p < 0.5) or any(abs(p - exc) < 1e-15 for exc in cfg.p_excluded):
        raise ValueError("p must be in (0, 0.5) and outside excluded values")
    if not (0.0 < x0 < 1.0) or x0 == 0.5:
        raise ValueError("x0 must be in (0, 1), excluding 0.5")
    if length < 0:
        raise ValueError("length must be nonnegative")


@_njit_deterministic
def _pwlcm_pair_numba(
    x0: float,
    p: float,
    discard_steps: int,
    length: int,
    quant_scale: float,
    x0_min: float,
    x0_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Numba-compiled bit-deterministic PWLCM generator yielding two independent byte arrays."""
    out_a = np.empty(length, dtype=np.uint8)
    out_b = np.empty(length, dtype=np.uint8)
    x = x0
    previous = -1.0
    span = x0_max - x0_min
    inv_p = 1.0 / p
    inv_half_minus_p = 1.0 / (0.5 - p)
    total = discard_steps + length
    out = 0
    for step in range(total):
        if x < p:
            x = x * inv_p
        elif x <= 0.5:
            x = (x - p) * inv_half_minus_p
        else:
            y = 1.0 - x
            if y < p:
                x = y * inv_p
            else:
                x = (y - p) * inv_half_minus_p
        if not (0.0 < x < 1.0) or x == 0.5 or x == previous:
            frac = ((step + 1) * 0.6180339887498949) % 1.0
            x = x0_min + frac * span
            if abs(x - 0.5) < 1e-12:
                x = x0_min + 0.25 * span
        previous = x
        if step >= discard_steps:
            q = np.int64(math.floor(x * quant_scale))
            out_a[out] = np.uint8(q & 0xFF)
            out_b[out] = np.uint8((q >> 8) & 0xFF)
            out += 1
    return out_a, out_b


def _pwlcm_pair_python(
    x0: float,
    p: float,
    discard_steps: int,
    length: int,
    quant_scale: float,
    x0_min: float,
    x0_max: float,
) -> tuple[bytes, bytes]:
    """Fast pure-Python bytearray PWLCM generator matching _pwlcm_pair_numba bit-for-bit."""
    out_a = bytearray(length)
    out_b = bytearray(length)
    x = float(x0)
    previous = -1.0
    span = x0_max - x0_min
    inv_p = 1.0 / p
    inv_half_minus_p = 1.0 / (0.5 - p)

    for step in range(discard_steps):
        if x < p:
            x = x * inv_p
        elif x <= 0.5:
            x = (x - p) * inv_half_minus_p
        else:
            y = 1.0 - x
            x = y * inv_p if y < p else (y - p) * inv_half_minus_p
        if not (0.0 < x < 1.0) or x == 0.5 or x == previous:
            frac = ((step + 1) * 0.6180339887498949) % 1.0
            x = x0_min + frac * span
            if abs(x - 0.5) < 1e-12:
                x = x0_min + 0.25 * span
        previous = x

    for out in range(length):
        if x < p:
            x = x * inv_p
        elif x <= 0.5:
            x = (x - p) * inv_half_minus_p
        else:
            y = 1.0 - x
            x = y * inv_p if y < p else (y - p) * inv_half_minus_p
        if not (0.0 < x < 1.0) or x == 0.5 or x == previous:
            frac = ((discard_steps + out + 1) * 0.6180339887498949) % 1.0
            x = x0_min + frac * span
            if abs(x - 0.5) < 1e-12:
                x = x0_min + 0.25 * span
        previous = x
        q = int(x * quant_scale)
        out_a[out] = q & 0xFF
        out_b[out] = (q >> 8) & 0xFF
    return bytes(out_a), bytes(out_b)


def pwlcm_byte_pair(
    x0: float,
    p: float,
    length: int,
    cfg: CryptoConfig = DEFAULT_CONFIG,
) -> tuple[bytes, bytes]:
    """Return two independent quantized PWLCM byte streams (low byte and next byte)."""
    _validate_pwlcm_args(x0, p, length, cfg)
    if length == 0:
        return b"", b""
    if cfg.quant_scale < 65536:
        # Fallback for tiny custom quant_scale: draw two consecutive steps per index.
        raw = pwlcm_sequence(x0, p, length * 2, cfg)
        return raw[0::2].tobytes(), raw[1::2].tobytes()
    if _numba_njit is not None:
        a_arr, b_arr = _pwlcm_pair_numba(
            float(x0), float(p), int(cfg.discard_steps), int(length),
            float(cfg.quant_scale), float(cfg.x0_min), float(cfg.x0_max),
        )
        return a_arr.tobytes(), b_arr.tobytes()
    return _pwlcm_pair_python(
        float(x0), float(p), int(cfg.discard_steps), int(length),
        float(cfg.quant_scale), float(cfg.x0_min), float(cfg.x0_max),
    )


def pwlcm_sequence(x0: float, p: float, length: int, cfg: CryptoConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Return a quantized PWLCM uint8 array of length ``length``."""
    _validate_pwlcm_args(x0, p, length, cfg)
    if length == 0:
        return np.empty(0, dtype=np.uint8)
    if _numba_njit is not None:
        a_arr, _ = _pwlcm_pair_numba(
            float(x0), float(p), int(cfg.discard_steps), int(length),
            float(cfg.quant_scale), float(cfg.x0_min), float(cfg.x0_max),
        )
        return a_arr
    a_bytes, _ = _pwlcm_pair_python(
        float(x0), float(p), int(cfg.discard_steps), int(length),
        float(cfg.quant_scale), float(cfg.x0_min), float(cfg.x0_max),
    )
    return np.frombuffer(a_bytes, dtype=np.uint8).copy()


def verify_determinism_reference(cfg: CryptoConfig = DEFAULT_CONFIG) -> dict[str, object]:
    """Generate deterministic PWLCM and Cat Map reference digests for cross-platform checks."""
    seq = pwlcm_sequence(0.3141592653589793, 0.2718281828459045, 32, cfg)
    sample = np.arange(16, dtype=np.uint8).reshape(4, 4, 1)
    perm = arnold_cat_map(sample, 2, 3, 7)
    restored = inv_arnold_cat_map(perm, 2, 3, 7)
    return {
        "pwlcm_first_16": seq[:16].tolist(),
        "cat_map_roundtrip_ok": bool(np.array_equal(sample, restored)),
        "cat_map_4x4_sample": perm[:, :, 0].tolist(),
    }
