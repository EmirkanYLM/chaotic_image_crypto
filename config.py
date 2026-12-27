"""Central, editable settings for the chaotic image cryptosystem and validators."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CryptoConfig:
    """Core parameters for KDF, PWLCM, Arnold Cat Map, diffusion, and packet format."""

    nonce_bytes: int = 16
    kdf_mode: str = "hkdf"
    hkdf_info: bytes = b"cat-pwlcm-v3.2"
    packet_version: int = 0x05
    p_min: float = 0.05
    p_max: float = 0.45
    # The offline scan detected short finite-precision cycles at 0.125 and 0.375.
    p_excluded: tuple[float, ...] = (0.125, 0.25, 0.375)
    x0_min: float = 0.01
    x0_max: float = 0.99
    discard_steps: int = 1000
    quant_scale: int = 10**14
    cat_iter_min: int = 5
    cat_iter_max: int = 20
    max_fixed_point_ratio: float = 0.02
    # v3.2: 3-pass circular-wrapped nonlinear diffusion (Fwd -> wrap -> Fwd -> Bwd) with distinct PWLCM streams.
    diffusion_passes: int = 3
    diffusion_rotations: tuple[int, int, int] = (3, 2, 1)
    diffusion_wrap_rotation: int = 5
    # True derives ch_step in [ch_step_min, ch_step_max] from KDF; False/0 disables;
    # a positive int uses that fixed channel step for backward compatibility.
    rgb_channel_offset: bool | int = True
    ch_step_min: int = 1
    ch_step_max: int = 5
    diffusion_seed_bytes: int = 3
    tag_bytes: int = 32

    def __post_init__(self) -> None:
        if self.nonce_bytes != 16:
            raise ValueError("packet format currently requires a 16-byte nonce")
        if self.kdf_mode not in ("hkdf", "argon2id"):
            raise ValueError("kdf_mode must be 'hkdf' or 'argon2id'")
        if not (0 <= self.packet_version <= 0xFF):
            raise ValueError("packet_version must fit in uint8")
        if not (0 < self.p_min < self.p_max < 0.5):
            raise ValueError("require 0 < p_min < p_max < 0.5")
        if not (0 < self.x0_min < self.x0_max < 1):
            raise ValueError("require 0 < x0_min < x0_max < 1")
        if self.discard_steps < 0 or self.quant_scale < 1:
            raise ValueError("discard_steps and quant_scale are out of range")
        if self.diffusion_passes != 3:
            raise ValueError("diffusion requires diffusion_passes == 3 (Fwd -> wrap -> Fwd -> Bwd)")
        if len(self.diffusion_rotations) != 3 or any(not (1 <= r <= 7) for r in self.diffusion_rotations):
            raise ValueError("diffusion_rotations must be three bit shifts in [1, 7]")
        if not (1 <= self.diffusion_wrap_rotation <= 7):
            raise ValueError("diffusion_wrap_rotation must be a bit shift in [1, 7]")
        r1, r2, r3 = self.diffusion_rotations
        if (r1 + r3) % 8 == 0 or (r2 + r3) % 8 == 0:
            raise ValueError("opposite-direction diffusion rotations must not cancel mod 8")
        if self.diffusion_seed_bytes < 3:
            raise ValueError("diffusion_seed_bytes must be at least three (one IV byte per pass)")
        if self.cat_iter_min < 0 or self.cat_iter_max < self.cat_iter_min:
            raise ValueError("invalid Cat Map iteration range")
        if not (0.0 < self.max_fixed_point_ratio <= 1.0):
            raise ValueError("max_fixed_point_ratio must be in (0, 1]")
        if self.ch_step_min < 1 or self.ch_step_max < self.ch_step_min:
            raise ValueError("invalid channel step range")
        if not isinstance(self.rgb_channel_offset, bool) and self.rgb_channel_offset < 0:
            raise ValueError("rgb_channel_offset must be bool or nonnegative int")
        if not (1 <= self.tag_bytes <= 32):
            raise ValueError("tag_bytes must be between 1 and 32")


DEFAULT_CONFIG = CryptoConfig()


@dataclass(frozen=True)
class ValidationConfig:
    """Settings for offline chaotic-dynamics calibration and Stage 4 security metrics."""

    # Stage 3: Offline chaotic dynamics validation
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

    # Stage 4: Security analysis and dynamic acceptance thresholds
    npcr_trials: int = 100
    npcr_alpha: float = 0.05
    corr_sample_pairs: int | None = None
    corr_sigma_limit: float = 3.0
    entropy_target: float = 7.9990
    entropy_min: float = 7.9970
    # Wu et al. (2013) Local Shannon Entropy: k=30 non-overlapping blocks of T_B=1936 pixels (alpha=0.05)
    local_entropy_blocks: int = 30
    local_entropy_block_pixels: int = 1936
    local_entropy_alpha: float = 0.05
    local_entropy_lower: float = 7.9019013
    local_entropy_upper: float = 7.9030373
    key_sensitivity_delta: float = 1e-14
    key_sensitivity_min_diff_pct: float = 99.5
    min_key_space_bits: int = 128
    noise_rate_low: float = 0.01
    noise_rate_high: float = 0.05
    crop_area_fraction: float = 1.0 / 16.0
    robustness_noise_low_min_psnr: float = 22.0
    robustness_crop_min_psnr: float = 19.0
    ssim_window_size: int = 11
    ssim_sigma: float = 1.5
    ssim_k1: float = 0.01
    ssim_k2: float = 0.03
    timing_runs: int = 3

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
        if self.npcr_trials < 1 or not (0.0 < self.npcr_alpha < 1.0):
            raise ValueError("invalid NPCR/UACI trial count or significance level")
        if self.corr_sample_pairs is not None and self.corr_sample_pairs < 2:
            raise ValueError("corr_sample_pairs must be None or at least 2")
        if self.corr_sigma_limit <= 0:
            raise ValueError("corr_sigma_limit must be positive")
        if not (0.0 < self.entropy_min <= self.entropy_target <= 8.0):
            raise ValueError("invalid entropy thresholds")
        if self.local_entropy_blocks < 1 or self.local_entropy_block_pixels < 256:
            raise ValueError("invalid local Shannon entropy block parameters")
        if not (0.0 < self.local_entropy_lower < self.local_entropy_upper <= 8.0):
            raise ValueError("invalid local Shannon entropy bounds")
        if self.key_sensitivity_delta <= 0 or not (0.0 < self.key_sensitivity_min_diff_pct <= 100.0):
            raise ValueError("invalid key sensitivity settings")
        if self.min_key_space_bits < 1:
            raise ValueError("min_key_space_bits must be positive")
        if not (0.0 <= self.noise_rate_low <= 1.0 and 0.0 <= self.noise_rate_high <= 1.0):
            raise ValueError("noise rates must be in [0, 1]")
        if not (0.0 < self.crop_area_fraction <= 1.0):
            raise ValueError("crop_area_fraction must be in (0, 1]")
        if self.ssim_window_size < 3 or self.ssim_window_size % 2 == 0 or self.ssim_sigma <= 0:
            raise ValueError("ssim_window_size must be an odd integer >= 3 and ssim_sigma positive")
        if self.timing_runs < 1:
            raise ValueError("timing_runs must be positive")


DEFAULT_VALIDATION_CONFIG = ValidationConfig()
