# Kod Rehberi (v3.1)

Bu dosya, projedeki Python modüllerinin ve ana fonksiyonların ne yaptığını açıklar.
Kod; v3.1 şifreleme/deşifreleme hattını, birim testlerini, 3. aşama çevrimdışı kaos
doğrulamasını ve 4. aşama güvenlik analizi metriklerini içerir.

## Genel akış

`encrypt_image` giriş görüntüsünü alır ve sırasıyla `(user_key, nonce)` üzerinden
anahtar çizelgesini türetir, görüntüyü kare boyuta sağdan ve alttan sıfırlarla tamamlar,
kanal bazlı Arnold Cat Map uygular, her geçiş için bağımsız birer PWLCM anahtar akışı
çifti üretir ve 3 geçişli bit-döndürmeli doğrusal olmayan difüzyon (`İleri(rotl3) →
Geri(rotl5) → Geri(rotl1)`) uygular. Sonucu `packet_version=0x04` başlığı ve HMAC-SHA256
etiketiyle `CipherPacket` olarak döndürür. `decrypt_image`, önce etiketi doğrular; sonra
vektörize ters difüzyon ve ters Cat Map adımlarını uygulayıp görüntüyü özgün `(M, N)`
boyutlarına kırparak geri verir.

## Dosyalar

### `__init__.py`

Temel arayüzleri dışa aktarır: `CryptoConfig`, `ValidationConfig`, `CipherPacket`,
`KeySchedule`, `derive_keys`, `encrypt_image`, `decrypt_image` ve tüm güvenlik metrikleri
(`compute_mse_psnr`, `compute_ssim`, `shannon_entropy`, `entropy_analysis`,
`local_shannon_entropy`, `neighbor_pixel_correlation`, `wu_critical_thresholds`,
`npcr_uaci_analysis`, `key_sensitivity_and_security`, `robustness_analysis`,
`timing_benchmark`, `uniform_image_stress_test`, `evaluate_image_security`).

### `config.py`

Tüm şifreleme ve doğrulama parametrelerini merkezi `frozen` `@dataclass` yapılarında tutar:

- `CryptoConfig`: `packet_version = 0x04`, `hkdf_info = b"cat-pwlcm-v3.1"`,
  `diffusion_passes = 3`, `diffusion_rotations = (3, 5, 1)`, `diffusion_seed_bytes = 3`,
  `p_excluded = (0.125, 0.25, 0.375)`, `quant_scale = 10**14`, `max_fixed_point_ratio = 0.02`.
- `ValidationConfig`: 3. aşama kaos doğrulama ayarları, 4. aşama NPCR/UACI/korelasyon/dayanıklılık
  eşikleri ve Wu (2013) Yerel Shannon Entropisi parametreleri (`k = 30`, `T_B = 1936`, `[7.9019013, 7.9030373]`).

### `chaos_maps.py`

- `cat_map_matrix_power`, `cat_map_is_identity`, `cat_map_fixed_point_count`, `arnold_cat_map`,
  `inv_arnold_cat_map`: 2×2 matris üssü ($M_k = A^k \bmod S$) ve Smith Normal Formu ile sabit nokta sayımı.
- `pwlcm_byte_pair` ve `pwlcm_sequence`: Numba kuruluysa `@numba.njit(fastmath=False)` ile, yoksa
  hızlı saf-Python `bytearray` döngüsüyle deterministik PWLCM bayt akışları üretir.

### `cryptosystem.py`

- `derive_keys`: HKDF-SHA256 (+ isteğe bağlı Argon2id) ile 3 bağımsız PWLCM `(x0, p)` çifti,
  doğrulanmış Cat Map parametreleri, 3 başlangıç baytı ve HMAC anahtarı türetir.
- `_diffuse_v31` ve `_inv_diffuse_v31`: 3 geçişli `İleri(rotl3) → Geri(rotl5) → Geri(rotl1)`
  mod-256 toplama + XOR difüzyonu ve vektörize ters difüzyon.
- `encrypt_image`, `decrypt_image` (HMAC zorunlu) ve yalnızca çevrimdışı analiz için
  `decrypt_packet_unauthenticated`.

### `chaos_validation.py`

3. aşama çevrimdışı kaos doğrulama modülüdür (Benettin LLE, Gottwald-Melbourne 0-1 testi,
Bonferroni düzeltmeli $\chi^2$ ve sonlu periyot taraması).

### `security_metrics.py`

4. aşama güvenlik analizi modülüdür: MSE/PSNR, Wang et al. (2004) SSIM, küresel Shannon entropisi,
Wu (2013) Yerel Shannon Entropisi (`local_shannon_entropy`), H/V/D komşu korelasyonu,
100-denemeli sabit anahtarlı Wu NPCR/UACI (tek deneme geçme oranlarıyla birlikte),
$\Delta = 10^{-14}$ parametre hassasiyeti, %1/%5 Salt & Pepper + 1/16 kırpma dayanıklılığı,
tam siyah/tam beyaz stres testi (`uniform_image_stress_test`) ve çalışma süresi ölçümü.

### `tests/test_cryptosystem.py`

Kayıpsız dönüşüm, gri, RGB, kare olmayan görüntüler, bozulmuş paket, yanlış anahtar,
`packet_version=0x04`, hızlı NPCR/UACI eşdeğerliği, yerel Shannon entropisi ve tam siyah/beyaz
görüntü regresyon testlerini içerir.

## Kapsam notu

Bu kod araştırma ve eğitim amaçlıdır. NPCR/UACI, entropi ve korelasyon testlerini geçmek
tek başına kriptografik güvenlik kanıtı değildir; üretim sistemlerinde standart AEAD
(AES-GCM, ChaCha20-Poly1305) kullanılmalıdır.
