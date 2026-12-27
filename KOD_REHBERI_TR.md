# Kod Rehberi

Bu dosya, projedeki Python modüllerinin ve ana fonksiyonların ne yaptığını açıklar.
Kod; v3.0 şifreleme/deşifreleme hattını, 3. aşama çevrimdışı kaos doğrulamasını ve
4. aşama güvenlik analizi metriklerini içerir.

## Genel akış

`encrypt_image` giriş görüntüsünü alır ve sırasıyla `(user_key, nonce)` üzerinden
anahtar çizelgesini türetir, görüntüyü kare boyuta sağdan ve alttan sıfırlarla tamamlar,
kanal bazlı Arnold Cat Map uygular, PWLCM anahtar dizisini üretir ve mod-256 toplama + XOR
tabanlı çift yönlü (ileri + geri) difüzyon uygular. Sonucu boyut bilgileri, nonce ve
HMAC-SHA256 bütünlük etiketiyle `CipherPacket` olarak döndürür. `decrypt_image`, önce
paketin etiketini doğrular; sonra difüzyon ve Cat Map adımlarını tersine uygulayıp
görüntüyü özgün `(M, N)` boyutlarına kırparak geri verir.

## Dosyalar

### `__init__.py`

Klasörü Python paketi yapar ve temel arayüzleri dışa aktarır:

- `CryptoConfig`, `DEFAULT_CONFIG`, `ValidationConfig`, `DEFAULT_VALIDATION_CONFIG`
- `CipherPacket`, `KeySchedule`, `derive_keys`, `encrypt_image`, `decrypt_image`
- `evaluate_image_security` ve 4. aşama metrik fonksiyonları (`compute_mse_psnr`,
  `compute_ssim`, `shannon_entropy`, `entropy_analysis`, `neighbor_pixel_correlation`,
  `wu_critical_thresholds`, `npcr_uaci_analysis`, `key_sensitivity_and_security`,
  `robustness_analysis`, `timing_benchmark`).

### `config.py`

Tüm şifreleme, kaos doğrulama ve güvenlik analizi parametrelerini merkezi `frozen`
`@dataclass` yapılarında toplar:

- `CryptoConfig`: `nonce_bytes`, `kdf_mode` (`"hkdf"` / `"argon2id"`), `hkdf_info`
  (`b"cat-pwlcm-v3"`), `packet_version` (`0x03`), `tag_bytes`, PWLCM aralıkları
  (`p_min`, `p_max`, `p_excluded = (0.125, 0.25, 0.375)`, `x0_min`, `x0_max`,
  `discard_steps = 1000`, `quant_scale = 10**14`), Cat Map parametreleri
  (`cat_iter_min`, `cat_iter_max`, `max_fixed_point_ratio = 0.02`,
  `rgb_channel_offset = True`, `ch_step_min = 1`, `ch_step_max = 5`) ve difüzyon ayarları.
- `ValidationConfig`: 3. aşama (LLE, 0-1 kaos testi, histogram/ki-kare) ve 4. aşama
  (`npcr_trials = 100`, `npcr_alpha = 0.05`, `corr_sample_pairs = None`,
  `corr_sigma_limit = 3.0`, entropi eşikleri, `key_sensitivity_delta = 1e-14`,
  gürültü/kırpma dayanıklılık eşikleri, SSIM pencere parametreleri ve `timing_runs`).

### `chaos_maps.py`

Kaotik dizi ve tam sayı konumsal permütasyon işlemlerini içerir:

- `cat_map_matrix_power`, `cat_map_is_identity`, `cat_map_fixed_point_count`,
  `cat_map_fixed_point_ratio`: $M_k = A^k \bmod S$ matris üssünü $O(\log k)$ adımda,
  sabit nokta sayısını ise 2×2 Smith Normal Formu ile $O(\log S)$ adımda tam hesaplar.
- `arnold_cat_map` ve `inv_arnold_cat_map`: kare HWC `uint8` görüntülere `int64`
  aritmetiği ve bileşik $M_k$ matrisiyle tek geçişli ileri/ters dönüşüm uygular.
- `pwlcm_sequence`: Numba kuruluysa `@numba.njit(fastmath=False)` ile, yoksa saf Python
  ile deterministik PWLCM yörüngesi üretir; dejenerasyon durumunda deterministik
  pertürbasyon uygular ve $\lfloor x_i \times \text{quant\_scale} \rfloor \bmod 256$ ile kuantize eder.
- `verify_determinism_reference`: platformlar arası determinizm kontrolü için referans çıktılar üretir.

### `cryptosystem.py`

Anahtar türetme, şifreleme, deşifreleme ve paket yapısını içerir:

- `CipherPacket`: sürüm, nonce, özgün boyutlar, kanal sayısı, kare kenarı, şifreli veri
  ve HMAC-SHA256 etiketini tutar (`to_bytes` / `from_bytes`).
- `KeySchedule` ve `derive_keys`: HKDF-SHA256 (veya isteğe bağlı Argon2id + HKDF-SHA256)
  ile `(x0, p, a, b, k_iter, ch_step, c0_fwd, c0_bwd, param_key, tag_key)` türetir.
  Her kanal için $M_{k_c} \not\equiv I \pmod S$ ve sabit nokta oranı $\le \text{max\_fixed\_point\_ratio}$
  koşulunu deterministik sayaçla doğrular.
- `_diffuse_forward_backward` ve `_inv_diffuse_forward_backward`: v3.0 planındaki
  mod-256 toplama + XOR çift yönlü difüzyonunu (`T_i = ((P_i + Z_i) mod 256) ^ T_{i-1} ^ Z_i`,
  `C_i = ((T_i + Z_{L-i+1}) mod 256) ^ C_{i+1} ^ Z_i`) ve tersini vektörize NumPy ile uygular.
- `encrypt_image` ve `decrypt_image`: üretim/ana giriş noktalarıdır; `decrypt_image` her zaman
  HMAC-SHA256 doğrulaması yapar.
- `decrypt_packet_unauthenticated`: yalnızca 4. aşama çevrimdışı dayanıklılık ve
  $\Delta = 10^{-14}$ parametre pertürbasyon deneyleri içindir.

### `chaos_validation.py`

3. aşama çevrimdışı kaos doğrulama modülüdür (`python -m chaotic_image_crypto.chaos_validation`):
Benettin LLE ($3 \cdot \text{SE}$ toleranslı), Gottwald-Melbourne 0-1 kaos testi ve
Bonferroni düzeltmeli $\chi^2$ + sonlu periyot taraması yürütür.

### `security_metrics.py`

4. aşama güvenlik analizi ve dinamik kabul kriterleri modülüdür. Harici SciPy/OpenCV/scikit-image
gerektirmeden saf NumPy ve Python standart kütüphanesiyle çalışır:

- `compute_mse_psnr`: kayıpsız geri dönüşüm ve bozulma MSE / PSNR (dB) ölçümü.
- `compute_ssim`: Wang et al. (2004) Gauss pencereli SSIM hesabı.
- `shannon_entropy` ve `entropy_analysis`: kanal bazlı ($H_R, H_G, H_B$) ve birleşik Shannon entropisi.
- `neighbor_pixel_correlation`: yatay, dikey ve diyagonal Pearson korelasyonu ve dinamik $3\sigma$ eşiği.
- `wu_critical_thresholds` ve `npcr_uaci_analysis`: aynı sabit `(K_user, nonce)` ile 100 tek-piksel
  LSB değişimi üzerinden ortalama NPCR/UACI ve görüntü boyutuna göre dinamik Wu kritik eşikleri.
- `key_sensitivity_and_security`: $x_0$ ve $p$ parametrelerinde $\Delta = 10^{-14}$ pertürbasyonla
  deşifreleme farkı, 1-bit kullanıcı anahtarı değişimi ve $\min(H(K_{\text{user}}), \text{parametre uzayı})$ etkin güvenlik hesabı.
- `robustness_analysis`: %1 ve %5 Salt & Pepper gürültüsü ile merkez 1/16 kırpma sonrası
  HMAC reddi kontrolü ve deşifreleme PSNR/SSIM ölçümü.
- `timing_benchmark`: şifreleme ve deşifreleme çalışma süresi (ms) ile veri işleme hızı (MB/s).
- `evaluate_image_security` ve CLI (`python -m chaotic_image_crypto.security_metrics`):
  tüm metrikleri tek JSON raporunda toplar; `--image` ile gerçek görüntü dosyalarını da analiz edebilir.

## Kapsam notu

Bu kod bir araştırma ve prototipleme uygulamasıdır; kriptografik olarak değerlendirilmiş
bir standart yerine geçmez. Kaos ve istatistiksel metrikler tek başına formal güvenlik
ispatı oluşturmaz.
