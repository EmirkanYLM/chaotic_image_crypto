# Chaotic Image Cryptosystem

Modular, deterministic research implementation of a chaotic image encryption pipeline:

1. **Key Schedule (`cryptosystem.derive_keys`)**: Derives per-message parameters from `(user_key, nonce)` using HKDF-SHA256 (with optional Argon2id key stretching via `kdf_mode="argon2id"`): three independent PWLCM parameter pairs `(x0_r, p_r)`, three diffusion IVs, an HMAC key, and per-channel Cat Map parameters validated via $M_k = A^k \bmod S$ against identity and fixed-point ratio limits.
2. **Permutation (`chaos_maps.arnold_cat_map`)**: Zero-pads grayscale/RGB input to a square ($S = \max(M, N)$) and applies integer-arithmetic Arnold's Cat Map with per-channel iteration offsets.
3. **Chaotic Keystreams & Circular-Wrapped 3-Pass Diffusion (`chaos_maps.pwlcm_byte_pair`, `cryptosystem.encrypt_image`)**: Generates three independent quantized PWLCM byte-stream pairs with deterministic degeneracy recovery, and applies three nonlinear bit-rotated passes with a circular wrap after Pass 1 (`Fwd(rotl3) -> T1[0] += rotl5(T1[L-1]) -> Fwd(rotl2) -> Bwd(rotl1)`). All three inverse passes are vectorized in NumPy.
4. **Authenticated Packet (`CipherPacket`, `decrypt_image`, `packet_version=0x05`)**: Packages header metadata, ciphertext, and an HMAC-SHA256 authentication tag. `decrypt_image` verifies the tag before reversing diffusion and permutation and cropping back to `(M, N)`.

All parameters and thresholds live in `config.py` (`CryptoConfig` and `ValidationConfig`).
The offline calibration excludes `p = 0.125`, `0.25`, and `0.375` from the default PWLCM
parameter set because finite-precision cycles were observed there.

## Tests & Offline Analysis

Run from inside `chaotic_image_crypto` with `PYTHONPATH=..` (or from `work`):

- **Unit & boundary diffusion tests** (lossless grayscale, RGB, non-square, corrupted packet, wrong key, local Shannon entropy, uniform stress, and first/last 16-position boundary test over 2,048 keys):
  ```bash
  python -m unittest discover -s tests -v
  python tests/test_boundary_diffusion.py
  ```
- **Stage 3 — Chaotic dynamics validation** (Benettin LLE, Gottwald-Melbourne 0-1 test, Bonferroni-corrected $\chi^2$ & period scan):
  ```bash
  python -m chaotic_image_crypto.chaos_validation
  ```
- **Stage 4 — Security metrics matrix** (lossless MSE/PSNR, global & Wu 2013 Local Shannon entropy, H/V/D neighbor correlation, 100-trial fixed-key Wu-threshold NPCR/UACI, $\Delta = 10^{-14}$ sensitivity & effective security, 1%/5% Salt & Pepper + 1/16 center-crop PSNR/SSIM robustness, uniform all-black/all-white stress tests, and runtime in ms):
  ```bash
  python -m chaotic_image_crypto.security_metrics --include-uniform
  ```

## Security Scope Note

This is a research and educational implementation, not a reviewed cryptographic standard.
Passing statistical tests such as NPCR, UACI, entropy, and correlation is a necessary sanity
check, not a proof of cryptographic security; production systems requiring confidentiality
and integrity should use a standard AEAD construction (e.g., AES-GCM or ChaCha20-Poly1305).
