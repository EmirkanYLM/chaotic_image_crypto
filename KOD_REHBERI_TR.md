# Kod Rehberi

Bu dosya, projedeki Python modüllerinin ve ana fonksiyonların ne yaptığını açıklar.
Kod; dairesel sarımlı 3-geçişli PWLCM difüzyon hattını (`packet_version=0x05`), birim ve
sınır stres testlerini, 3. aşama çevrimdışı kaos doğrulamasını ve 4. aşama güvenlik
analizi metriklerini içerir.

## Genel akış

`encrypt_image` giriş görüntüsünü alır ve sırasıyla `(user_key, nonce)` üzerinden
anahtar çizelgesini türetir, görüntüyü kare boyuta sağdan ve alttan sıfırlarla tamamlar,
kanal bazlı Arnold Cat Map uygular, her geçiş için bağımsız birer PWLCM anahtar akışı
çifti üretir ve dairesel sarımlı 3 geçişli bit-döndürmeli doğrusal olmayan difüzyon
(`İleri(rotl3) → T1[0] += rotl5(T1[L-1]) → İleri(rotl2) → Geri(rotl1)`) uygular. Sonucu
`packet_version=0x05` başlığı ve HMAC-SHA256 etiketiyle `CipherPacket` olarak döndürür.
`decrypt_image`, önce etiketi doğrular; sonra vektörize ters difüzyon (ters sarım dahil)
ve ters Cat Map adımlarını uygulayıp görüntüyü özgün `(M, N)` boyutlarına kırparak geri verir.

## Dosyalar

### `__init__.py`

Temel arayüzleri dışa aktarır: `CryptoConfig`, `ValidationConfig`, `CipherPacket`,
`KeySchedule`, `derive_keys`, `encrypt_image`, `decrypt_image` ve tüm güvenlik metrikleri.

### `config.py`

Tüm şifreleme ve doğrulama parametrelerini merkezi `frozen` `@dataclass` yapılarında tutar:

- `CryptoConfig`: `packet_version = 0x05`, `hkdf_info = b"cat-pwlcm-v3.2"`,
  `diffusion_passes = 3`, `diffusion_rotations = (3, 2, 1)`, `diffusion_wrap_rotation = 5`,
  `diffusion_seed_bytes = 3`, `p_excluded = (0.125, 0.25, 0.375)`, `quant_scale = 10**14`,
  `max_fixed_point_ratio = 0.02`. Zıt yönlü geçiş döndürmelerinin mod 8'de birbirini
  iptal etmemesi (`(r1 + r3) % 8 != 0` ve `(r2 + r3) % 8 != 0`) doğrulanır.
- `ValidationConfig`: 3. aşama kaos doğrulama ayarları, 4. aşama NPCR/UACI/korelasyon/dayanıklılık
  eşikleri ve Wu (2013) Yerel Shannon Entropisi parametreleri (`k = 30`, `T_B = 1936`, `[7.9019013, 7.9030373]`).

### `chaos_maps.py`

- `cat_map_matrix_power`, `cat_map_is_identity`, `cat_map_fixed_point_count`, `arnold_cat_map`,
  `inv_arnold_cat_map`: 2×2 matris üssü ($M_k = A^k \bmod S$) ve Smith Normal Formu ile sabit nokta sayımı.
- `pwlcm_byte_pair` ve `pwlcm_sequence`: Numba kuruluysa `@numba.njit(fastmath=False)` ile, yoksa
  saf-Python `bytearray` döngüsüyle deterministik PWLCM bayt akışları üretir (mevcut test
  ortamında Numba kurulu olmadığı için tüm süre ölçümleri saf Python + NumPy ile alınmıştır).

### `cryptosystem.py`

- `derive_keys`: HKDF-SHA256 (+ isteğe bağlı Argon2id) ile 3 bağımsız PWLCM `(x0, p)` çifti,
  doğrulanmış Cat Map parametreleri, 3 başlangıç baytı ve HMAC anahtarı türetir.
- `_diffuse_passes` ve `_inv_diffuse_passes`: dairesel sarımlı 3 geçişli difüzyon ve vektörize tersi.
- `encrypt_image`, `decrypt_image` (HMAC zorunlu) ve yalnızca çevrimdışı analiz için
  `decrypt_packet_unauthenticated`.

### `chaos_validation.py` ve `security_metrics.py`

- `chaos_validation.py`: 3. aşama çevrimdışı Benettin LLE, Gottwald-Melbourne 0-1 testi ve
  Bonferroni düzeltmeli $\chi^2$ + sonlu periyot taraması.
- `security_metrics.py`: MSE/PSNR, Wang et al. (2004) SSIM, küresel ve Wu (2013) Yerel
  Shannon entropisi, H/V/D korelasyon, 100-denemeli sabit anahtarlı Wu NPCR/UACI,
  $\Delta = 10^{-14}$ hassasiyet, %1/%5 Salt & Pepper ve 1/16 kırpma dayanıklılığı, tam siyah/beyaz
  stres testi ve çalışma süresi ölçümü.

### `tests/`

- `tests/test_cryptosystem.py`: Kayıpsız dönüşüm, gri, RGB, kare olmayan görüntüler, bozulmuş paket,
  yanlış anahtar, `packet_version=0x05`, hızlı NPCR/UACI eşdeğerliği, yerel Shannon entropisi ve
  tam siyah/beyaz regresyon testleri.
- `tests/test_boundary_diffusion.py`: Permüte dizinin ilk 16 ve son 16 konumunda 2.048+ anahtarla
  en kötü NPCR/UACI değerini raporlayan sınır çökme stres testi.

## Kapsam notu

Bu kod araştırma ve eğitim amaçlıdır. NPCR/UACI, entropi ve korelasyon testlerini geçmek
tek başına kriptografik güvenlik kanıtı değildir; üretim sistemlerinde standart AEAD
(AES-GCM, ChaCha20-Poly1305) kullanılmalıdır.
