# PAD Engine (`v1.4.0`)

Modelsiz, deterministik ve açıklanabilir **Sunum Saldırısı Tespiti (PAD)** ve **5 Katmanlı Deepfake Süzgeci** Python paketi.

> Üst düzey mimari, İngilizce rehber ve sürüm geçmişi için: [../README.md](../README.md) · [../README.en.md](../README.en.md) · [../CHANGELOG.md](../CHANGELOG.md)

## Kurulum

```bash
pip install -e ".[all]"          # tam kurulum (API + benchmark + dev)
# veya yalnızca çekirdek:
pip install -e .
```

## CLI Giriş Noktaları

| Komut | İşlev |
|---|---|
| `pad-engine kanallar` | 15 kayıtlı analiz kanalını ve yük ağırlıklarını listeler. |
| `pad-engine analiz <dosya> [--profil thresholds.json]` | Sunum saldırısı (PAD) analizi çalıştırır. |
| `pad-engine deepfake <dosya> [--profil thresholds.json] [--html rapor.html] [--paralel]` | 5 katmanlı deepfake süzgeci çalıştırır. |
| `pad-engine tam <dosya> [--profil thresholds.json] [--html rapor.html] [--paralel]` | 15 benzersiz kanalı tek geçişte çalıştırır (PAD + Deepfake). |
| `pad-engine tara <dizin> [--mod deepfake\|pad\|tam] [--jsonl out.jsonl] [--csv out.csv] [--paralel N]` | Klasörü hata izolasyonlu toplu tarar ve özet üretir. |
| `pad-engine sunucu [--demo] [--profil thresholds.json]` | FastAPI REST servisini ve tarayıcı demosunu tek komutla başlatır. |
| `pad-calibrate-deepfake --set <yol> --cikti-profil thresholds.json` | Veri kümesinden sürümlü kalibrasyon profili üretir. |
| `pad-evaluate-deepfake --set <yol> [--profil thresholds.json]` | Deepfake süzgecini değerlendirir (`ROC-AUC`, `EER`, `ACER`, güven dağılımları). |
| `pad-evaluate --set <yol> [--profil thresholds.json]` | PAD motorunu değerlendirir (`ISO/IEC 30107-3`). |

## REST API Uçları

| Uç | İşlev |
|---|---|
| `GET /saglik` | Servis durumu, sürüm, kanallar, boyut limitleri ve aktif kalibrasyon profili |
| `GET /sozlesme` | Ortak JSON sözleşmesi (`PadReport.to_contract()` + `suzgec`) |
| `POST /analiz` · `POST /analiz_base64` | PAD modu (multipart / base64) |
| `POST /deepfake` · `POST /deepfake_base64` | Deepfake 5 katman modu (multipart / base64) |
| `POST /tam_analiz` · `POST /tam_analiz_base64` | Tek geçişte PAD + Deepfake (15 benzersiz kanal) |
| `POST /incele?mod=pad\|deepfake\|tam` · `POST /incele_base64` | Birleşik mod ucu |
| `GET /demo/` | Tarayıcı demosu (`PAD_SERVE_DEMO=1` ile) |

### Güvenlik Ortam Değişkenleri
- `PAD_MAX_IMAGE_BYTES` (varsayılan `15728640`)
- `PAD_MAX_VIDEO_BYTES` (varsayılan `52428800`)
- `PAD_MAX_BASE64_BYTES` (varsayılan `15728640`)
- `PAD_MAX_CONCURRENT` (varsayılan `4` — eşzamanlı analiz semaforu)
- `PAD_CORS_ORIGINS` (varsayılan `http://127.0.0.1:8770,http://localhost:8770,http://127.0.0.1:8010,http://localhost:8010`)
- `PAD_CALIBRATION_PROFILE` (isteğe bağlı `thresholds.json` yolu)
- `PAD_SERVE_DEMO` (`1` ise `/demo/` sunulur)

## Test ve Lint

```bash
ruff check .
pytest -v
```

`pad_mini_katkisi` testleri CI'da otomatik çalışır; kardeş `pad_mini` deposuyla doğrudan çalıştırmak için bkz. [../pad_mini_katkisi/README.md](../pad_mini_katkisi/README.md).
