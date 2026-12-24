# Değişiklik Günlüğü (Changelog)

Tüm sürümler `orijinal-v0.3` anı dalı korunarak `v1` geliştirme hattında üretilmiştir.

## `v1.4.0` — Tek Geçişli Motor, Paralellik, HTML Rapor ve Toplu Tarama
- **Tek geçişli birleşik analiz (`pad.unified.UnifiedAnalyzer`):** `PAD` (11) ve `Deepfake` (8) iş yükleri 4 ortak kanalı tekrar hesaplamadan 15 benzersiz kanalla tek seferde çalıştırılır; çapraz hakem kararı (`birlesik_risk`, `birlesik_karar`, `birincil_bulgu`) üretilir.
- **Bit-for-bit deterministik paralellik:** `PadEngine(paralel=True)` ve `DeepfakeSuzgeci(paralel=True)` kanalları `ThreadPoolExecutor` ile çalıştırıp kanonik sırada birleştirir; sonuçlar sıralı koşumla birebir aynıdır.
- **Thread-safety, SHA-256 ve video yüz takibi:** `io_utils._yuz_dedektoru()` thread-local hale getirildi; her girdiye `ctx.meta["sha256"]` parmak izi eklendi; `video_yukle()` periyodik IoU+EMA yüz yenilemesi kazandı.
- **Çevrimdışı etkileşimli HTML rapor (`pad.report_html` / `--html`):** Sıfır CDN bağımlılıklı, XSS korumalı (`html.escape()`), Orijinal ↔ Isı Haritası sürgülü adli rapor.
- **Toplu klasör tarayıcı (`pad.batch` / `pad-engine tara`):** Hata izolasyonlu JSONL + CSV çıktı, opsiyonel dosya paralelliği.
- **Bloklamayan FastAPI & ısı haritası izolasyonu:** `run_in_threadpool` + `asyncio.Semaphore` (`PAD_MAX_CONCURRENT`), çapraz istek ısı haritası sızıntısını kapatan `PadReport.heatmap_array`, `/tam_analiz` + `/tam_analiz_base64` uçları ve tarayıcı demosunda **Tam (PAD+DF)** 3. modu.

## `v1.3.0` — Açık Kaynak Vitrin ve Opsiyonel Hibrit Arayüz
- `pad.verifier` eklendi: sıfır ML bağımlılıklı `ExternalVerifier` protokolü, `VerifierResult`, `EscalationPolicy`, `HybridReport` ve `HybridPipeline`.
- `pad/__init__.py` dışa aktarımları güncellendi (`PadEngine`, `DeepfakeSuzgeci`, `CalibrationProfile`, `HybridPipeline` vb.).
- Türkçe [README.md](README.md), İngilizce [README.en.md](README.en.md) ve mimari Mermaid diyagramları güncellendi.
- Çekirdek saflık testi (`torch`/`tensorflow`/`onnxruntime` vb. yok) ve hibrit doğrulayıcı testleri eklendi.

## `v1.2.0` — REST API Güvenliği, Demo ve Docker
- `service/app.py`: `ServiceConfig` ve `create_app()` fabrikası; akışlı dosya boyutu limiti (HTTP 413), uzantı/MIME/magic-byte doğrulaması (HTTP 415), ortam değişkenli CORS, Windows/Linux garantili geçici dosya temizliği.
- Birleşik `/incele` ve `/incele_base64` uçları (`mod=pad|deepfake`) ve isteğe bağlı `/demo` statik sunumu eklendi.
- `demo/web/index.html`: Deepfake (5 katman) ↔ PAD mod anahtarı, sunucudan gelen ısı haritasının çizimi düzeltildi, dinamik sürüm etiketi.
- `pad-engine sunucu --demo` tek komut başlatma, güncellenmiş `demo/BASLAT.bat`, `Dockerfile` ve `.dockerignore` eklendi.

## `v1.1.0` — Gerçek Veri Seti Benchmark ve Kalibrasyon Profili
- `pad/calibration.py`: sürümlü ve doğrulamalı `thresholds.json` (`CalibrationProfile`, `kalibrasyon_yukle`, `kalibrasyon_kaydet`) eklendi.
- `PadEngine`, `DeepfakeSuzgeci` ve `pad.cli` (`--profil`) profili kod değiştirmeden ve global sabitleri bozmadan yükler.
- `tools/datasets.py`: `FaceForensics++`, `Celeb-DF`, `GenImage`, `CASIA-FASD`, Türkçe/İngilizce CSV ve iki dizin için benchmark adaptörü eklendi.
- `tools/kalibre_deepfake.py`, `tools/evaluate_deepfake.py` ve `tools/evaluate.py`: `veri_kaynagi` (`sentetik` vs `gercek`) ayrımı, kanal/katman bazlı ROC-AUC, EER, ACER ve güven dağılımları eklendi.
- Varsayılan referans profil eklendi: `pad-engine/profiles/thresholds.synthetic.default.json`.

## `v1.0.0` — Paketleme, Test Altyapısı ve CI
- `pad-engine/pyproject.toml` ve `tools/__init__.py` eklendi; `opencv-python-headless>=4.8,<5` kısıtıyla OpenCV 5 çakışması önlendi.
- Tüm `sys.path.insert` yamaları kaldırıldı; `pad-engine`, `pad-evaluate`, `pad-evaluate-deepfake`, `pad-calibrate-deepfake` giriş noktaları tanımlandı.
- Eski `_selftest_*.py` betikleri kapsamlı `pytest` paketine taşındı (kenar durumları, determinizm, sözleşme kilidi, API duman testleri ve `pad_mini_katkisi` uyumluluk testi).
- `.github/workflows/ci.yml` eklendi (Linux + Windows, `ruff` + `pytest` + CLI/FastAPI smoke).

## `v0.3-orijinal` (`orijinal-v0.3` dalı — dokunulmaz)
- 15 analiz kanalı, 5 katmanlı modelsiz deepfake süzgeci, kanal bazlı temiz taban düzeltmesi (`TEMIZ_TABAN`), `pad_mini_katkisi/` CFA PreControl modülü ve ilk FastAPI/demo sürümü.
