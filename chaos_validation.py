"""Offline validation of PWLCM chaotic dynamics.

Run with ``python -m chaotic_image_crypto.chaos_validation`` from the ``work``
directory. This is a calibration/regression tool, not an encryption operation.
"""

from __future__ import annotations

import json
import math
from statistics import mean, stdev

import numpy as np

from .config import (CryptoConfig, DEFAULT_CONFIG, DEFAULT_VALIDATION_CONFIG,
                     ValidationConfig)


def _pwlcm_step(x: float, p: float) -> float:
    if x < p:
        return x / p
    if x <= 0.5:
        return (x - p) / (0.5 - p)
    reflected = 1.0 - x
    if reflected < p:
        return reflected / p
    return (reflected - p) / (0.5 - p)


def _theoretical_lyapunov(p: float) -> float:
    q = 2.0 * p
    binary_entropy = -q * math.log(q) - (1.0 - q) * math.log(1.0 - q)
    return math.log(2.0) + binary_entropy


def benettin_lyapunov(p: float, x0: float, steps: int,
                       delta0: float = 1e-12) -> dict:
    """Estimate LLE from a renormalized tangent perturbation (Benettin method).

    The one-dimensional map has an analytic local derivative. The tangent
    perturbation is renormalized to ``delta0`` each step, so the accumulated
    log-stretch and its standard error avoid finite-difference cancellation.
    """
    if not (0 < p < 0.5) or not (0 < x0 < 1) or x0 == 0.5:
        raise ValueError("invalid PWLCM initial condition or parameter")
    if steps < 2 or delta0 <= 0:
        raise ValueError("steps must be at least two and delta0 positive")
    x = x0
    log_stretches = []
    for _ in range(steps):
        if x < p or x > 1.0 - p:
            slope = 1.0 / p
        else:
            slope = 1.0 / (0.5 - p)
        # Benettin normalization: delta <- delta0 after recording each stretch.
        normalized_stretch = abs(slope * delta0) / delta0
        log_stretches.append(math.log(normalized_stretch))
        x = _pwlcm_step(x, p)
        if not (0.0 < x < 1.0) or x == 0.5:
            return {"lambda_hat": float("-inf"), "standard_error": 0.0,
                    "theoretical": _theoretical_lyapunov(p), "passed": False,
                    "reason": "orbit reached a degenerate state"}
    estimate = mean(log_stretches)
    standard_error = stdev(log_stretches) / math.sqrt(steps)
    theoretical = _theoretical_lyapunov(p)
    passed = (estimate > math.log(2.0) and
              abs(estimate - theoretical) < 3.0 * standard_error)
    return {"lambda_hat": estimate, "standard_error": standard_error,
            "theoretical": theoretical, "passed": passed}


def _pwlc_sequence(x0: float, p: float, length: int, discard: int) -> np.ndarray:
    x = float(x0)
    total = discard + length
    series = np.empty(length, dtype=np.float64)
    out = 0
    for i in range(total):
        x = _pwlcm_step(x, p)
        if not (0.0 < x < 1.0) or x == 0.5:
            raise ArithmeticError("PWLCM orbit reached a degenerate state")
        if i >= discard:
            series[out] = x
            out += 1
    return series


def zero_one_chaos_test(series: np.ndarray, c_count: int = 100,
                        seed: int = 42) -> dict:
    """Gottwald-Melbourne 0-1 test using correlation of M_c(n) with n."""
    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 1 or values.size < 100:
        raise ValueError("series must be one-dimensional with at least 100 values")
    if c_count < 1:
        raise ValueError("c_count must be positive")
    values = values - np.mean(values)
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(math.pi / 5.0, 4.0 * math.pi / 5.0, c_count)
    nmax = max(2, values.size // 10)
    base = np.arange(values.size - nmax, dtype=np.int64)
    offsets = np.arange(1, nmax + 1, dtype=np.int64)[:, None]
    n_values = np.arange(1, nmax + 1, dtype=np.float64)
    estimates = []
    for c in frequencies:
        phase = c * np.arange(values.size, dtype=np.float64)
        pc = np.cumsum(values * np.cos(phase))
        qc = np.cumsum(values * np.sin(phase))
        delta_p = pc[base[None, :] + offsets] - pc[base]
        delta_q = qc[base[None, :] + offsets] - qc[base]
        msd = np.mean(delta_p * delta_p + delta_q * delta_q, axis=1)
        corr = np.corrcoef(n_values, msd)[0, 1]
        estimates.append(float(corr) if math.isfinite(float(corr)) else 0.0)
    return {"median_k": float(np.median(estimates)), "k_values": estimates}


def _regularized_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a,x), for chi-square p-values."""
    if a <= 0 or x < 0:
        raise ValueError("invalid incomplete-gamma arguments")
    if x == 0:
        return 1.0
    eps, tiny, max_iter = 1e-14, 1e-300, 10000
    log_factor = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        term = total = 1.0 / a
        ap = a
        for _ in range(max_iter):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        p = total * math.exp(log_factor)
        return min(1.0, max(0.0, 1.0 - p))

    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(abs(b), tiny)
    if b < 0:
        d = -d
    h = d
    for i in range(1, max_iter + 1):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        change = d * c
        h *= change
        if abs(change - 1.0) < eps:
            break
    return min(1.0, max(0.0, math.exp(log_factor) * h))


def _histogram_check(p: float, x0: float, crypto: CryptoConfig,
                     validation: ValidationConfig, samples: int,
                     test_count: int) -> dict:
    x = x0
    counts = np.zeros(validation.histogram_bins, dtype=np.int64)
    seen = {}
    period = None
    for step in range(samples):
        if step < validation.histogram_period_limit:
            prior = seen.get(x)
            if prior is not None:
                period = step - prior
                break
            seen[x] = step
        x = _pwlcm_step(x, p)
        if not (0.0 < x < 1.0) or x == 0.5:
            return {"p": p, "passed": False, "period": 0,
                    "reason": "orbit collapsed to a degenerate state"}
        if step >= crypto.discard_steps:
            index = min(int(x * validation.histogram_bins), validation.histogram_bins - 1)
            counts[index] += 1

    observed = int(np.sum(counts))
    if period is not None:
        return {"p": p, "passed": False, "period": period,
                "samples": observed, "reason": "finite-precision period detected"}
    if observed < validation.histogram_bins:
        return {"p": p, "passed": False, "period": None, "samples": observed,
                "reason": "insufficient samples after transient discard"}
    expected = observed / validation.histogram_bins
    chi_square = float(np.sum((counts - expected) ** 2 / expected))
    dof = validation.histogram_bins - 1
    p_value = _regularized_gamma_q(dof / 2.0, chi_square / 2.0)
    return {"p": p, "passed": p_value >= validation.histogram_alpha_family / test_count,
            "period": None, "samples": observed,
            "chi_square": chi_square, "p_value": p_value}


def _parameter_grid(crypto: CryptoConfig, validation: ValidationConfig) -> list[float]:
    span = crypto.p_max - crypto.p_min
    count = int(math.floor(span / validation.histogram_grid_step + 1e-12))
    values = [crypto.p_min + i * validation.histogram_grid_step
              for i in range(count + 1)]
    if not math.isclose(values[-1], crypto.p_max, rel_tol=0.0, abs_tol=1e-12):
        values.append(crypto.p_max)
    return [round(p, 12) for p in values
            if not any(abs(p - q) < 1e-12 for q in crypto.p_excluded)]


def run_offline_validation(crypto: CryptoConfig = DEFAULT_CONFIG,
                           validation: ValidationConfig = DEFAULT_VALIDATION_CONFIG) -> dict:
    """Run LLE, 0-1 chaos, and Bonferroni-corrected histogram checks offline."""
    grid = _parameter_grid(crypto, validation)
    rng = np.random.default_rng(validation.random_seed)

    lle_results = []
    for p in grid:
        x0 = float(rng.uniform(crypto.x0_min, crypto.x0_max))
        if abs(x0 - 0.5) < 1e-12:
            x0 = crypto.x0_min
        result = benettin_lyapunov(p, x0, validation.lle_steps, validation.lle_delta0)
        result["p"] = p
        lle_results.append(result)

    zero_one_results = []
    selected_indices = np.linspace(0, len(grid) - 1,
                                   min(validation.zero_one_p_samples, len(grid)), dtype=int)
    for index in sorted(set(int(i) for i in selected_indices)):
        p = grid[index]
        x0 = float(rng.uniform(crypto.x0_min, crypto.x0_max))
        if abs(x0 - 0.5) < 1e-12:
            x0 = crypto.x0_min
        try:
            series = _pwlc_sequence(x0, p, validation.zero_one_series_length,
                                    crypto.discard_steps)
            result = zero_one_chaos_test(series, validation.zero_one_c_count,
                                         validation.random_seed + index)
            result["passed"] = result["median_k"] >= validation.zero_one_minimum
        except ArithmeticError as error:
            result = {"passed": False, "median_k": 0.0, "reason": str(error)}
        result["p"] = p
        zero_one_results.append(result)

    retained_sample_count = max(validation.histogram_samples,
                                validation.histogram_period_limit)
    sample_count = retained_sample_count + crypto.discard_steps
    histogram_results = []
    for p in grid:
        x0 = float(rng.uniform(crypto.x0_min, crypto.x0_max))
        if abs(x0 - 0.5) < 1e-12:
            x0 = crypto.x0_min
        histogram_results.append(_histogram_check(p, x0, crypto, validation,
                                                  sample_count, len(grid)))

    return {
        "seed": validation.random_seed,
        "grid_points": len(grid),
        "histogram_samples_per_parameter": retained_sample_count,
        "lle": {"passed": sum(bool(item["passed"]) for item in lle_results),
                "total": len(lle_results), "results": lle_results},
        "zero_one": {"passed": sum(bool(item["passed"]) for item in zero_one_results),
                     "total": len(zero_one_results), "results": zero_one_results},
        "histogram": {"passed": sum(bool(item["passed"]) for item in histogram_results),
                      "total": len(histogram_results),
                      "alpha_adjusted": validation.histogram_alpha_family / len(grid),
                      "results": histogram_results},
    }


def main() -> None:
    result = run_offline_validation()
    summary = {name: {key: value for key, value in section.items() if key != "results"}
               for name, section in result.items() if isinstance(section, dict)}
    print(json.dumps({"seed": result["seed"], "grid_points": result["grid_points"],
                      "histogram_samples_per_parameter": result[
                          "histogram_samples_per_parameter"], **summary},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
