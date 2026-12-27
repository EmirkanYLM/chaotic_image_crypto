"""Chaotic sequence and integer permutation primitives for the cipher pipeline."""

import numpy as np

from .config import CryptoConfig, DEFAULT_CONFIG


def arnold_cat_map(image: np.ndarray, a: int, b: int, iterations: int) -> np.ndarray:
    """Apply the forward integer Arnold map to a square HWC uint8 image."""
    if image.ndim != 3 or image.shape[0] != image.shape[1]:
        raise ValueError("Cat Map input must be square HWC")
    if image.dtype != np.uint8:
        raise TypeError("image must use uint8")
    side = image.shape[0]
    if side < 2:
        return image.copy()
    for _ in range(iterations):
        rows, cols = np.indices((side, side), dtype=np.int64)
        new_rows = (rows + a * cols) % side
        new_cols = (b * rows + (a * b + 1) * cols) % side
        moved = np.empty_like(image)
        moved[new_rows, new_cols, :] = image[rows, cols, :]
        image = moved
    return image


def inv_arnold_cat_map(image: np.ndarray, a: int, b: int, iterations: int) -> np.ndarray:
    """Undo the forward integer Arnold map on a square HWC uint8 image."""
    if image.ndim != 3 or image.shape[0] != image.shape[1]:
        raise ValueError("Cat Map input must be square HWC")
    if image.dtype != np.uint8:
        raise TypeError("image must use uint8")
    side = image.shape[0]
    if side < 2:
        return image.copy()
    rows, cols = np.indices((side, side), dtype=np.int64)
    mapped_rows = (rows + a * cols) % side
    mapped_cols = (b * rows + (a * b + 1) * cols) % side
    for _ in range(iterations):
        restored = np.empty_like(image)
        restored[rows, cols, :] = image[mapped_rows, mapped_cols, :]
        image = restored
    return image


def pwlcm_sequence(x0: float, p: float, length: int, cfg: CryptoConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Return a quantized PWLCM byte stream; fail clearly on degenerate orbit."""
    if not (0.0 < p < 0.5) or p in cfg.p_excluded:
        raise ValueError("p must be in (0, 0.5) and outside excluded values")
    if not (0.0 < x0 < 1.0) or x0 == 0.5:
        raise ValueError("x0 must be in (0, 1), excluding 0.5")
    if length < 0:
        raise ValueError("length must be nonnegative")
    total = cfg.discard_steps + length
    values = np.empty(length, dtype=np.uint8)
    x = float(x0)
    out = 0
    previous = None
    for step in range(total):
        if x < p:
            x = x / p
        elif x <= 0.5:
            x = (x - p) / (0.5 - p)
        else:
            y = 1.0 - x
            x = y / p if y < p else (y - p) / (0.5 - p)
        if not (0.0 < x < 1.0) or x == 0.5 or x == previous:
            raise ArithmeticError("PWLCM orbit reached a configured degeneracy")
        previous = x
        if step >= cfg.discard_steps:
            values[out] = int(x * cfg.quant_scale) & 0xFF
            out += 1
    return values
