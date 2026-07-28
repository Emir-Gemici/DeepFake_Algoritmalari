# ArVis PAD Engine — Grup 1: Fraud Detection & Deepfake

**Çok katmanlı sunum saldırısı (Presentation Attack) tespit motoru.**
ArVis DeepTech/AI 2026 staj programı, Grup 1 — algoritma çekirdeği.

Canlı kimlik doğrulama sırasında **ekrandan video replay, basılı poster/fotoğraf,
maske, 3D baskı kafa ve deepfake/GenAI** girişimlerini tek bir görüntü/videodan
tespit eder. Her karar; saldırı türü, 0–100 risk skoru, Gerçek/Şüpheli/Yüksek Risk
sınıflandırması, kanıt cümleleri ve manipülasyon ısı haritası ile birlikte üretilir
ve Grup 4 orkestratörüne ortak JSON sözleşmesiyle aktarılır.

> Bu depo, staj sunumundaki **moiré deseni** çalışmasının doğrudan uygulamasıdır:
> ekran replay saldırısının en güçlü fiziksel imzası moirédir ve `moire` kanalı
> bu projenin yıldızıdır (bkz. aşağıdaki metrikler).

---

## Mimari

```
        görüntü / video
              │
     ┌────────▼─────────┐   yüz tespiti, kare çıkarımı (OpenCV)
     │   io_utils        │
     └────────┬─────────┘
              │  AnalysisContext (kareler + yüz kutusu)
     ┌────────▼───────────────────────────────────────────┐
     │                 8 ANALİZ KANALI                      │
     │  moire · doku · keskinlik · parlama · ekran_kenari   │
     │  sikistirma · rppg(video) · zamansal(video)          │
     │  her biri -> attack_score, confidence, kanıt, ısı    │
     └────────┬───────────────────────────────────────────┘
              │  list[ChannelResult]
     ┌────────▼─────────┐   güvenle ağırlıklı ortalama + en güçlü kanıt
     │     fusion        │   -> risk 0-100, karar, saldırı türü, açıklama
     └────────┬─────────┘
     ┌────────▼─────────┐   kanal ısı haritalarını harmanla, pano üret
     │     heatmap       │
     └────────┬─────────┘
              ▼
        PadReport ──► to_contract() ──► Grup 4 orkestratörü (ortak JSON)
              │
        CLI · REST API · tarayıcı demosu
```

Kanallar bir **kayıt defterine** (`@kanal_kaydet`) eklenir; yeni kanal eklemek
için tek bir dosya yazıp `pad/channels/__init__.py`'ye bir satır eklemek yeterlidir.
Her kanal, ölçüm koşulu kötüyse (yüz yok, kare az, sinyal gürültülü) **güvenini
düşürür**; `confidence=0` olan kanal karardan tamamen çıkar. Bu dürüstlük, sistemin
kanıt üretemediği yerde kanıt uydurmamasını sağlar.

## Analiz kanalları

| Kanal | Yöntem | Yakaladığı saldırı | Ağırlık |
|---|---|---|---|
| **moire** | 2B FFT + radyal beyazlatma; ekran piksel ızgarasının moiré tepesi | ekran replay | **1.6** |
| **rppg** | POS + CHROM ile cilt renginde nabız (0.7–4 Hz); canlılık | replay/baskı/maske (canlılık yok) | 1.4 |
| **doku** | HSV+YCbCr uzayında LBP histogramları (Boulkenafet 2016) | baskı, yeniden yakalama | 1.3 |
| **ekran_kenari** | Canny+Hough ile cihaz/kağıt çerçevesi ve düz alan tespiti | ekran/poster çerçevesi | 1.2 |
| **wavelet** | Haar DWT alt bantları (LL/LH/HL/HH), enerji-basıklık-entropi, yön asimetrisi | yeniden yakalama, GenAI, ekran ızgarası | 1.2 |
| **residual** | Gaussian yüksek geçiren artık: σ²<sub>R</sub>, K<sub>R</sub>, H<sub>R</sub> + gradyan yön entropisi | deepfake/GenAI, ekran/yazıcı deseni | 1.1 |
| **zamansal** | Optik akış + homografi; düzlemsel hareket ve titreme | replay (video) | 1.1 |
| **parlama** | Spekülarite alanı, dinamik aralık, mavi kayma | ekran parlaması | 1.0 |
| **dct_jpeg** | 8×8 DCT kuantalama kafesi, double-JPEG, bölgesel sıkıştırma tutarsızlığı | düzenlenmiş/yamalı görüntü | 1.0 |
| **keskinlik** | Yüksek frekans kaybı + blok bazlı düzlemsellik | baskı, yeniden örnekleme | 0.9 |
| **sikistirma** | ELA + 8×8 JPEG ızgara enerjisi + medyan gürültü artığı | deepfake/GenAI, düzenleme | 0.6 |

Kanallar iki aileye ayrılır ve füzyonda aile dengesi gözetilir: *fiziksel/canlılık*
(moire, rppg, ekran_kenari, zamansal, parlama, keskinlik) ve *adli/artefakt*
(doku, wavelet, residual, dct_jpeg, sikistirma). Adli aile 5 kanala çıktığında toplam
ağırlığı fiziksel aileyi bastırmasın diye `sikistirma` 0.8 → 0.6'ya çekildi; ELA/ızgara
ölçümlerinin bir kısmı artık `dct_jpeg` ve `residual` tarafından daha derin ölçülüyor.

Füzyon iki fikri birleştirir: (1) güvenle ağırlıklı ortalama — kanalların
uzlaşması; (2) **en güçlü kanıt** payı — tek bir net fiziksel imza (ör. belirgin
moiré tepesi) tek başına şüphe için yeterlidir. Yüksek riskte bile **güven < 0.35**
ise sistem otomatik RET vermez, işlemi insan incelemesine yönlendirir.

## Kurulum

```bash
pip install numpy opencv-python scipy scikit-learn matplotlib fastapi uvicorn
# (torch ve PIL zaten kuruluysa gerekmez; motor yalnızca yukarıdakileri kullanır)
```

Windows'ta çalıştırma komutu `py -3`'tür (aşağıdaki örneklerde öyle geçer).

## Kullanım

### 1) Komut satırı
```bash
py -3 -m pad.cli kanallar                         # kayıtlı kanalları listele
py -3 -m pad.cli analiz foto.jpg                  # tek görüntü
py -3 -m pad.cli analiz video.mp4 --pano rapor.png --json cikti.json
py -3 -m pad.cli analiz foto.jpg --kanallar moire,doku,parlama
```
Çıkış kodu: `KABUL→0`, `INSAN_INCELEMESI→2`, `RED→3` (otomasyon/CI için).

### 2) REST servisi (Grup 4 orkestratörü için)
```bash
py -3 -m uvicorn service.app:app --host 0.0.0.0 --port 8010
```
| Uç | İşlev |
|---|---|
| `GET /saglik` | servis durumu, model sürümü, kanallar |
| `GET /sozlesme` | ortak uzman araç sözleşmesi (örnek şema) |
| `POST /analiz` | multipart dosya (görüntü/video) |
| `POST /analiz_base64` | JSON gövdesinde base64 görüntü (+ isteğe bağlı ısı haritası) |

### 3) Tarayıcı demosu (sunum için)
`demo/web/index.html` dosyasını çift tıklayın. Kurulum/sunucu gerekmez, webcam ile
gerçek zamanlı çalışır. Kamera açılmazsa **örnek desen üret** ve **dosya yükle**
düğmeleriyle yine çalışır — sunumda kamera sorununda demo ölmez. Canlı moiré
spektrumu, ısı haritası kaplaması ve kanal katkı çubukları gösterilir.

## Ölçülen başarım

Gerçek yüz/saldırı veri seti elimizde olmadığı için, saldırıların **fiziksel
imzalarını** modelleyen sentetik bir değerlendirme seti üretilir
(`tools/make_dataset.py`) ve motordan geçirilir (`tools/evaluate.py`).

24 gerçek + 24 saldırı (ekran replay, poster baskı, düşük kalite JPEG) üzerinde:

| Metrik | Değer |
|---|---|
| AUC | **1.000** |
| EER | **%0.0** |
| ACER (APCER+BPCER)/2 | **%0.0** |
| Gerçek / Saldırı ortalama risk | **23.5 / 57.3** (ayrım 33.8 puan) |

Kart 4/5/6 kanalları (dct_jpeg, wavelet, residual) eklendiğinde kanal sayısı 8 → 11 oldu
ve ayrım genişledi: gerçek/saldırı ortalaması **25.7 / 52.7 → 23.5 / 57.3**
(27.0 → 33.8 puan). Yeni kanalların tekil AUC'leri: `dct_jpeg` 1.000, `residual` 1.000,
`wavelet` 0.969.

**Saldırı türüne göre uzman kanal AUC — moiré, ekran replay'i kusursuz ayırıyor:**

| Saldırı türü | En güçlü kanallar (AUC) |
|---|---|
| ekran_replay | **moire=1.00**, ekran_kenari=1.00, parlama=1.00 |
| poster_baski | keskinlik=1.00, parlama=1.00, doku=1.00 |
| dusuk_kalite_jpeg | sikistirma=1.00, doku=1.00, moire=0.90 |

Grafikler: `data/rapor/roc.png`, `data/rapor/kanal_auc.png`. Örnek panolar:
`data/pano_gercek.png`, `data/pano_saldiri.png`.

> ⚠️ **Dürüstlük notu.** Bu metrikler **sentetik** saldırı simülasyonlarından elde
> edilmiştir; gerçek saldırı verisinde başarım farklı (ve düşük) olacaktır. Buradaki
> sayılar algoritmaların **ayırt etme yeteneğinin** göstergesidir, sahada elde
> edilecek doğruluk değildir. Sentetik sette her saldırı doku istatistiğini
> bozduğu için `doku` kanalı tüm türlerde AUC=1.0 alır; gerçekte yüksek çözünürlüklü
> ekran/kaliteli baskı dokuyu korur ve **moiré/rPPG gibi fiziksel kanallar
> belirleyici** hâle gelir.

## Sınırlamalar ve dürüst kapsam

- **Sentetik değerlendirme.** Yukarıdaki uyarı geçerli. İlk fırsatta gerçek PAD
  veri setleriyle (ör. izinli açık setler) yeniden kalibre edilmelidir.
- **Eğitimsiz, klasik yöntemler.** Tüm kanallar sinyal/görüntü işlemeye dayanır;
  eğitilmiş derin PAD/FAS modeli yoktur. Bu, 4 haftalık MVP için bilinçli tercihtir
  (internet/GPU/veri bağımlılığı olmadan çalışır) — sonraki adım CNN/ViT tabanlı
  FAS modelleridir.
- **rPPG kısa videoda kanıt üretmez.** 30 kareden az videoda `rppg` güvenini 0'a
  düşürür ve karara katılmaz — bu bilinçli dürüstlüktür.
- **Maske ve 3D baskı kafa** için özel kanal yoktur; bunlar rPPG (canlılık) ve
  doku/parlama üzerinden dolaylı yakalanır. Belge de bunları ileri hedef sayıyor.
- Kanal eşikleri sentetik veriyle kalibre edildi; kod içinde adlandırılmış sabitler
  olarak ve gerekçeleriyle belgelendi (gerçek veriyle güncellenmeli).

## Yarın için 5 dakikalık demo akışı

1. **Açılış (30 sn).** `demo/web/index.html`'i tam ekran aç. "Bu, canlı doğrulamada
   birinin ekrandan/kağıttan sizi kandırmasını yakalayan sistemin algoritma çekirdeği."
2. **Canlı moiré (90 sn).** Kamerayı aç, kendi yüzünü göster → risk düşük (GERÇEK).
   Sonra **telefonundaki bir yüz fotoğrafını kameraya tut** → moiré spektrumunda
   tepe belirir, risk skoru fırlar (YÜKSEK RİSK). Sağdaki FFT spektrumunu göster:
   "ekranın piksel ızgarası bu tepeyi üretiyor — çıplak gözle görünmeyen imza."
3. **Isı haritası (30 sn).** H'ye bas → şüpheli bölgelerin (çerçeve + yüz) ısı
   haritası kaplaması. "Sadece 'sahte' demiyoruz, nerede olduğunu da gösteriyoruz."
4. **Terminal / motor (60 sn).** `py -3 -m pad.cli analiz data/pano_saldiri...`
   yerine hazır panoyu göster: 8 kanal, katkı yüzdeleri, kanıt cümleleri.
   "Tek bir kanala güvenmiyoruz; 8 fiziksel kanıt oyluyor."
5. **Metrikler + entegrasyon (60 sn).** `data/rapor/kanal_auc.png`: her uzman kanal
   kendi saldırısında AUC 1.0. Sonra `GET /sozlesme`: "Çıktımız Grup 4
   orkestratörünün beklediği ortak JSON — puzzle parçamız hazır." Dürüstlük notunu
   söyle: "Sayılar sentetik sette; sıradaki iş gerçek veriyle kalibrasyon."

## Depo yapısı

```
arvis-pad/
├─ pad/
│  ├─ types.py        ortak veri tipleri + to_contract() sözleşmesi
│  ├─ base.py         BaseChannel + kanal kayıt defteri
│  ├─ io_utils.py     yükleme, yüz tespiti, FFT/sigmoid yardımcıları
│  ├─ fusion.py       risk füzyonu, karar, açıklama üretimi
│  ├─ heatmap.py      ısı haritası harmanlama + sunum panosu
│  ├─ engine.py       PadEngine orkestratörü
│  ├─ cli.py          komut satırı arayüzü
│  └─ channels/       8 analiz kanalı
├─ service/app.py     FastAPI REST servisi
├─ tools/
│  ├─ make_dataset.py sentetik değerlendirme seti üretici
│  ├─ evaluate.py     ROC/AUC/EER/ACER + kanal AUC
│  └─ _selftest_*.py  kanal ve video/API öz-testleri
└─ demo/web/index.html  tarayıcı demosu (webcam, tek dosya)
```

Öz-testler: `py -3 tools/_selftest_channels.py` ve
`py -3 tools/_selftest_video_api.py`.
