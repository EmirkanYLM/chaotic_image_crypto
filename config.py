"""Central, editable settings for the encryption prototype."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CryptoConfig:
    nonce_bytes: int = 16
    hkdf_info: bytes = b"cat-pwlcm-template-v1"
    packet_version: int = 1
    p_min: float = 0.05
    p_max: float = 0.45
    # The offline scan detected short finite-precision cycles at 0.125 and 0.375.
    p_excluded: tuple[float, ...] = (0.125, 0.25, 0.375)
    x0_min: float = 0.01
    x0_max: float = 0.99
    discard_steps: int = 1000
    quant_scale: int = 1 << 32
    cat_iter_min: int = 5
    cat_iter_max: int = 20
    rgb_channel_offset: int = 2
    diffusion_seed_bytes: int = 2
    tag_bytes: int = 32

    def __post_init__(self) -> None:
        if self.nonce_bytes != 16:
            raise ValueError("packet format currently requires a 16-byte nonce")
        if not (0 < self.p_min < self.p_max < 0.5):
            raise ValueError("require 0 < p_min < p_max < 0.5")
        if not (0 < self.x0_min < self.x0_max < 1):
            raise ValueError("require 0 < x0_min < x0_max < 1")
        if self.discard_steps < 0 or self.quant_scale < 1:
            raise ValueError("discard_steps and quant_scale are out of range")
        if self.diffusion_seed_bytes < 1:
            raise ValueError("diffusion_seed_bytes must be at least one")
        if self.cat_iter_min < 0 or self.cat_iter_max < self.cat_iter_min:
            raise ValueError("invalid Cat Map iteration range")
        if not (1 <= self.tag_bytes <= 32):
            raise ValueError("tag_bytes must be between 1 and 32")


DEFAULT_CONFIG = CryptoConfig()


@dataclass(frozen=True)
class ValidationConfig:
    """Settings for offline chaotic-dynamics calibration and regression checks."""

    random_seed: int = 42
    lle_steps: int = 10_000
    lle_delta0: float = 1e-12
    lle_sigma_limit: float = 3.0
    zero_one_c_count: int = 100
    zero_one_series_length: int = 5_000
    zero_one_p_samples: int = 3
    histogram_grid_step: float = 0.005
    histogram_bins: int = 256
    histogram_samples: int = 100_000
    histogram_alpha_family: float = 0.01
    histogram_period_limit: int = 100_000
    lle_minimum: float = 0.6931471805599453
    zero_one_minimum: float = 0.98

    def __post_init__(self) -> None:
        if self.lle_steps < 2 or self.lle_delta0 <= 0:
            raise ValueError("LLE steps and perturbation must be positive")
        if self.lle_sigma_limit <= 0:
            raise ValueError("lle_sigma_limit must be positive")
        if self.zero_one_c_count < 1 or self.zero_one_series_length < 100:
            raise ValueError("0-1 test requires frequencies and a series of at least 100")
        if self.zero_one_p_samples < 1:
            raise ValueError("zero_one_p_samples must be positive")
        if self.histogram_grid_step <= 0 or self.histogram_bins < 2:
            raise ValueError("invalid histogram grid or bin count")
        if self.histogram_samples < self.histogram_bins:
            raise ValueError("histogram_samples must be at least histogram_bins")
        if not (0 < self.histogram_alpha_family < 1):
            raise ValueError("histogram_alpha_family must be in (0, 1)")
        if self.histogram_period_limit < 2:
            raise ValueError("histogram test and period limits must be positive")


DEFAULT_VALIDATION_CONFIG = ValidationConfig()
