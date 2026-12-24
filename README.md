# DeepFake Algoritmaları — Modelsiz Matematiksel Tespit (`v1.4.0`)

[English README](README.en.md) · [Sürüm Geçmişi / Changelog](CHANGELOG.md) · [PAD Engine Rehberi](pad-engine/README.md)

Deepfake fotoğraf ve videoları ile sunum saldırılarını (ekran replay, baskı, maske) **eğitilmiş hiçbir model kullanmadan** art arda gelen matematiksel süzgeçlerle inceleyen, tekrarlanabilir ve açıklanabilir açık kaynak mühendislik kütüphanesi.

Her karar bir fiziksel/istatistiksel ölçüme ve sürümlü eşik profiline kadar geri izlenebilir; çekirdekte CNN, ViT, SVM veya öğrenilmiş füzyon yoktur.

---

## Mimari

```mermaid
flowchart LR
    A["Görüntü / Video"] --> B["io_utils<br/>(yüz & kare çıkarımı)"]
    B --> C{"Modelsiz Çekirdek<br/>15 Analiz Kanalı"}
    C --> D["PAD Motoru<br/>(11 kanal)"]
    C --> E["Deepfake Süzgeci<br/>(5 katman, 8 kanal)"]
    D --> F["Sürümlü Kalibrasyon<br/>(thresholds.json)"]
    E --> F
    F --> G["PadReport.to_contract()<br/>risk · karar · kanıt · ısı haritası"]
    G --> H{"Opsiyonel EscalationPolicy"}
    H -- "şüpheli / inceleme" --> I["ExternalVerifier<br/>(dış eklenti protokolü)"]
    H -- "temiz / red" --> J["CLI · FastAPI REST · Demo"]
    I --> J
```

### Beş Katmanlı Deepfake Süzgeci
1. **FFT (`genai_spektrum`, `moire`)** — 2× büyütme kafesi (`{0, ±1/4, ±1/2}` vs `{±1/8, ±3/8}` farkı), ekran piksel ızgarası.
2. **DCT (`dct_jpeg`)** — 8×8 kuantalama kafesi, çift JPEG, bölgesel sıkıştırma tutarsızlığı.
3. **Kalıntı (`residual`, `sensor_izi`)** — `R = I − G_σ*I` momentleri, gradyan yön entropisi, yüz ↔ arka plan CFA/demosaic farkı (yokluk skorlanmaz).
4. **Wavelet (`wavelet`)** — Haar LL/LH/HL/HH alt bantları, ölçekler arası bozunum ve yön asimetrisi.
5. **Bütünlük (`harman_siniri`, `zamansal_genai`)** — Yüz ovalinde kalıntı spektral karakter basamağı; videoda kare kare üretim kararsızlığı.

---

## Depo Yapısı

| Klasör | İçerik |
|---|---|
| `pad-engine/` | Paketlenmiş Python kütüphanesi (`pyproject.toml`), 15 kanal, `PadEngine`, `DeepfakeSuzgeci`, `CalibrationProfile`, `HybridPipeline`, CLI, sertleştirilmiş FastAPI servisi, tarayıcı demosu, `Dockerfile`, benchmark/kalibrasyon araçları ve `pytest` paketi. |
| `pad_mini_katkisi/` | `pad_mini` PreControl sözleşmesine uyumlu bağımsız CFA/sensör kaynak-tutarlılığı modülü ve 7 testi (bozulmadan korunur). |
| `.github/workflows/ci.yml` | Windows ve Linux üzerinde otomatik `ruff` + `pytest` + CLI/FastAPI duman testi. |

---

## Hızlı Başlangıç

```bash
cd pad-engine
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[all]"
```

### CLI Kullanımı
```bash
pad-engine kanallar
pad-engine deepfake supheli.jpg --profil profiles/thresholds.synthetic.default.json --pano pano.png --json cikti.json
pad-engine analiz foto.jpg --json pad_cikti.json --html pad_rapor.html
pad-engine tam supheli.jpg --paralel --html birlesik_rapor.html --json tam.json
pad-engine tara ./ornekler --mod tam --paralel 4 --jsonl rapor.jsonl --csv ozet.csv
pad-engine sunucu --demo    # API + demo: http://127.0.0.1:8010/demo/
```
Otomasyon çıkış kodları: `KABUL → 0`, `INSAN_INCELEMESI → 2`, `RED → 3`.

### Gerçek Veri Seti Kalibrasyonu ve Değerlendirme
```bash
# Gerçek veri seti (FaceForensics++, Celeb-DF, GenImage, CASIA-FASD, CSV veya iki dizin)
pad-calibrate-deepfake --set /yol/FaceForensicsPP --format faceforensics --mod tumu --cikti-profil thresholds.real.json
pad-evaluate-deepfake --set /yol/FaceForensicsPP --format faceforensics --profil thresholds.real.json --cikti rapor_gercek

# Sentetik hızlı deneme (raporda açıkça SENTETİK olarak etiketlenir)
python -m tools.make_deepfake_dataset --adet 32 --cikti data/eval_deepfake
pad-evaluate-deepfake --set data/eval_deepfake --veri-kaynagi sentetik --cikti data/rapor_deepfake
```

### Docker
```bash
cd pad-engine
docker build -t pad-engine:1.3.0 .
docker run --rm -p 8010:8010 pad-engine:1.3.0
# Tarayıcı demosu: http://127.0.0.1:8010/demo/
```

### Opsiyonel Harici Doğrulayıcı (Hibrit Arayüz)
```python
from pad import DeepfakeSuzgeci, EscalationPolicy, HybridPipeline, VerifierResult

class OrnekDogrulayici:
    name = "kurum-ici-dogrulayici"
    def verify(self, ctx, report):
        return VerifierResult(
            verifier_name=self.name,
            verdict="SUPHELI",
            score=0.62,
            confidence=0.80,
            evidence=["Harici servis incelemesi tamamlandı"],
        )

hat = HybridPipeline(
    core=DeepfakeSuzgeci(profil="pad-engine/profiles/thresholds.synthetic.default.json"),
    verifier=OrnekDogrulayici(),
    policy=EscalationPolicy(),  # varsayılan: yalnızca INSAN_INCELEMESI vakalarında çağrılır
)
```

---

## Sürüm Geçmişi

| Sürüm | Dal / Etiket | Özet |
|---|---|---|
| `0.3.0` | `orijinal-v0.3` / `v0.3-orijinal` | Dokunulmaz anı sürümü (orijinal motor + temiz taban düzeltmesi). |
| `1.0.0` | `v1` / `v1.0.0` | `pyproject.toml`, `sys.path.insert` temizliği, `pytest` paketi, GitHub Actions CI. |
| `1.1.0` | `v1` / `v1.1.0` | Gerçek veri seti adaptörü (`FaceForensics++`, `Celeb-DF`, `GenImage`, `CASIA-FASD`, CSV), sürümlü `thresholds.json` profili ve güven dağılımları. |
| `1.2.0` | `v1` / `v1.2.0` | REST API sertleştirme (boyut/MIME/magic-byte, CORS, garantili geçici dosya temizliği), iki modlu demo, ısı haritası düzeltmesi ve `Dockerfile`. |
| `1.3.0` | `v1` / `v1.3.0` | Türkçe/İngilizce açık kaynak dokümantasyon, `CHANGELOG.md` ve opsiyonel `ExternalVerifier` / `HybridPipeline` sözleşmesi. |
| `1.4.0` | `v1` / `v1.4.0` | Tek geçişli `UnifiedAnalyzer` (`tam`, 15 kanal tekrarsız), deterministik paralel çalıştırma, thread-safe yüz takibi + SHA-256, çevrimdışı etkileşimli HTML rapor (`--html`), toplu klasör tarayıcı (`tara`), bloklamayan FastAPI eşzamanlılığı + istek bazlı ısı haritası izolasyonu ve 3 modlu demo. |

---

## Dürüstlük Notu ve Bilinen Sınırlar

- **Sentetik ≠ saha doğruluğu:** Depodaki varsayılan profil (`thresholds.synthetic.default.json`) ve örnek raporlar sentetik veriden gelir. Gerçek saha başarımı ancak gerçek ve izinli veri setleriyle kalibrasyon sonrası ölçülebilir.
- **Modelsiz çekirdek sınırı:** Çekirdek kasıtlı olarak eğitimsizdir; yüksek çözünürlüklü ekran/baskı veya yeni nesil üreticiler bazı tekil sinyalleri bastırabilir.
- **Ayırt etmeyen özellikler skora zorlanmaz:** Ölçümde ayırmadığı görülen göstergeler (ör. ham yüz/arka plan enerji farkı, güç yasası uyum artığı) skordan çıkarılır; CFA yokluğu asla tek başına kanıt sayılmaz.
- Tek başına güvenlik katmanı değildir; kimlik doğrulama ve enjeksiyon savunmasıyla birlikte kullanılmalıdır.

---

## Literatür Dayanağı

- Odena, Dumoulin, Olah — *Deconvolution and Checkerboard Artifacts*, Distill 2016
- Durall, Keuper, Keuper — *Watch your Up-Convolution*, CVPR 2020
- Zhang, Karaman, Chang — *Detecting and Simulating Artifacts in GAN Fake Images*, WIFS 2019
- Corvi et al. — *On the detection of synthetic images generated by diffusion models*, ICASSP 2023
- Popescu & Farid — *Exposing Digital Forgeries in Color Filter Array Interpolated Images*, IEEE TSP 2005
- Ferrara et al. — *Image Forgery Localization via Fine-Grained Analysis of CFA Artifacts*, IEEE TIFS 2012
- Patel, Han, Jain — *Secure Face Unlock: Spoof Detection on Smartphones*, IEEE TIFS 2016
- Garcia & Queiroz — *Face-Spoofing 2D-Detection Based on Moiré-Pattern Analysis*, IEEE TIFS 2015
