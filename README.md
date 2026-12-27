# Chaotic Image Cryptosystem (v3.0)

Modular, deterministic research implementation of a chaotic image encryption pipeline:

1. **Key Schedule (`cryptosystem.derive_keys`)**: Derives per-message parameters from `(user_key, nonce)` using HKDF-SHA256 (with optional Argon2id key stretching via `kdf_mode="argon2id"`), and validates each channel's Cat Map matrix $M_k = A^k \bmod S$ against identity and fixed-point ratio limits.
2. **Permutation (`chaos_maps.arnold_cat_map`)**: Zero-pads grayscale/RGB input to a square ($S = \max(M, N)$) and applies integer-arithmetic Arnold's Cat Map with per-channel iteration offsets.
3. **Chaotic Keystream & Bidirectional Diffusion (`chaos_maps.pwlcm_sequence`, `cryptosystem.encrypt_image`)**: Generates a quantized PWLCM byte stream ($\lfloor x_i \times 10^{14} \rfloor \bmod 256$) with deterministic degeneracy recovery, and applies forward + backward mod-256 addition and XOR diffusion.
4. **Authenticated Packet (`CipherPacket`, `decrypt_image`)**: Packages header metadata, ciphertext, and an HMAC-SHA256 authentication tag. `decrypt_image` verifies the tag before reversing diffusion and permutation and cropping back to `(M, N)`.

All parameters and thresholds live in `config.py` (`CryptoConfig` and `ValidationConfig`).
The offline calibration excludes `p = 0.125`, `0.25`, and `0.375` from the default PWLCM
parameter set because finite-precision cycles were observed there.

## Offline Validation & Security Analysis

Run from the `work` directory:

- **Stage 3 — Chaotic dynamics validation** (Benettin LLE, Gottwald-Melbourne 0-1 test, Bonferroni-corrected $\chi^2$ & period scan):
  ```bash
  python -m chaotic_image_crypto.chaos_validation
  ```
- **Stage 4 — Security metrics matrix** (lossless MSE/PSNR, per-channel & joint Shannon entropy, H/V/D neighbor pixel correlation, 100-trial fixed-key Wu-threshold NPCR/UACI, $\Delta = 10^{-14}$ parameter sensitivity & effective security, 1%/5% Salt & Pepper + 1/16 center-crop PSNR/SSIM robustness, and runtime in ms):
  ```bash
  python -m chaotic_image_crypto.security_metrics
  python -m chaotic_image_crypto.security_metrics --image proje.jpg
  ```

## Security Scope Note

This is a research and educational implementation, not a reviewed cryptographic standard.
Statistical chaos metrics do not constitute a formal security proof; production systems
requiring confidentiality and integrity should use a standard AEAD construction (e.g., AES-GCM or ChaCha20-Poly1305).
