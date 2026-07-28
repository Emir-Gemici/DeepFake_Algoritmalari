"""
Spekülarite ve ekran parlaması kanalı (`parlama`).

FİZİKSEL GEREKÇE
----------------
Shafer'ın dikromatik yansıma modeline (Shafer, 1985) göre bir dielektrik
yüzeyden gelen ışık difüz (gövde) ve speküler (yüzey) bileşenlerin toplamıdır.
Cilt, mikro-pürüzlü bir dielektriktir: Torrance–Sparrow (1967) çerçevesinde
mikro-yüzey normallerinin dağılımı geniş olduğu için cilt spekülariteleri
KÜÇÜK, KESKİN kenarlı ve yüzey normalinin kameraya baktığı ÇIKINTILARDA
(burun sırtı, alın, elmacık kemiği) LOKALİZEDİR. Speküler bileşen kaynağın
rengini taşıdığından çevresindeki sıcak (kırmızıya kayan) difüz cilt renginden
ani bir sıçramayla ayrılır; dolayısıyla HSV uzayında yüksek V, düşük S ve
YÜKSEK KENAR GRADYANI üretir.

Buna karşılık LCD/OLED panel yüzeyi ve parlak fotoğraf kağıdı makro ölçekte
düzlemsel ve pürüzsüzdür. Ortam ışığını nokta nokta değil, GENİŞ ve YUMUŞAK
kenarlı bir "veiling glare" (örtücü parlama) lekesi olarak yansıtır. Ayrıca
yeniden çekim (recapture) zinciri iki ek iz bırakır:

* Tonal aralık daralması: panelin sonlu kontrast oranı (tipik 1000:1, siyah
  seviyesi sıfır değil) ile kameranın pozlaması üst üste binince V
  histogramının (p99 - p1) aralığı gerçek sahneye göre belirgin biçimde
  küçülür; histogram uçlarda kırpılır.
* Beyaz noktası kayması: tüketici panellerinin beyaz noktası D65'ten soğuktur
  (7000–9000 K). Yeniden çekimde B/R oranı 1'in üzerine kayar; buna karşın
  cilt ve cilt spekülariteleri sıcak taraftadır (B/R < 1).

LİTERATÜR DAYANAĞI
------------------
* Shafer (1985), "Using color to separate reflection components" — dikromatik
  yansıma modeli.
* Torrance & Sparrow (1967) — mikro-yüzey speküler yansıma modeli.
* Wen, Han & Jain (2015), "Face Spoof Detection with Image Distortion
  Analysis", IEEE TIFS — IDA öznitelikleri: speküler yansıma oranı/dağılımı,
  bulanıklık, kromatik moment ve renk çeşitliliği. Bu kanal IDA'nın speküler
  ve kromatik bileşenlerinin eğitimsiz (eşik tabanlı) karşılığıdır.
* Boulkenafet, Komulainen & Hadid (2015/2016) — HSV/YCbCr renk uzaylarının
  sunum saldırısı tespitinde RGB'ye üstünlüğü.
* Tan & Ikeuchi (2005) — speküler/difüz ayrıştırmada doygunluk temelli ölçüt.

Kanal tek kare ile çalışır (requires_video=False) ve ekran replay saldırısına
işaret eder.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import sigmoid_esik
from ..types import SALDIRI_EKRAN_REPLAY, AnalysisContext, ChannelResult

# --- bölge/ölçek sabitleri -------------------------------------------------
# Yüz kutusuna eklenen pay: alın üstü ve çene altı parlamaları da görülsün.
YUZ_PAYI = 0.12
# Analiz görüntüsünün en uzun kenarı. 512 px, 400 ms hedefinin çok altında
# kalırken parlama lekesi/keskin spekülarite ayrımını korur.
ANALIZ_MAKS_KENAR = 512
# Bu boyutun altındaki ROI'de morfolojik sınır ölçümü anlamsızlaşır.
MIN_ROI_KENAR = 24

# --- parlama maskesi -------------------------------------------------------
# Spekülarite tanımı gereği nadirdir: V kanalının en parlak %3'ü aday alınır.
PARLAMA_YUZDELIK = 97.0
# Mutlak taban: karanlık bir sahnenin "en parlak %3"ü fiziksel olarak parlama
# değildir. 140/255 ≈ 0.55 luma, tipik 8-bit sRGB'de parlama alt sınırı.
PARLAMA_V_TABAN = 140.0
# Dikromatik modelde saf speküler bileşen kaynağın rengini taşır ve doygunluğu
# düşürür; cildin difüz doygunluğu tipik olarak S ≈ 0.20–0.45'tir.
DOYGUNLUK_ORANI = 0.25
DOYGUNLUK_ESIGI = DOYGUNLUK_ORANI * 255.0

# --- kenar yumuşaklığı -----------------------------------------------------
# 3x3 Sobel bir A genlikli basamağa ≈ 4A yanıt verir; gri seviye/piksel
# birimine dönmek için kazanca bölünür.
SOBEL_KAZANC = 4.0
# Sınır bandında 25 gri seviye/piksel ve üzeri "keskin" sayılır (cilt
# spekülaritesi tipik olarak 40–100 gri/px sıçrar; ekran parlaması 2–8).
KENAR_GRAD_DOYUM = 25.0
# Sınır bandı bu piksel sayısının altındaysa yumuşaklık ölçümü güvenilmezdir.
MIN_SINIR_PIKSEL = 60
# Renk sıcaklığı için parlama maskesinde gereken asgari piksel sayısı.
MIN_PARLAMA_PIKSEL = 40

# --- sigmoid eşikleri (attack_score bileşenleri) ---------------------------
# En büyük bağlı parlama bileşeninin ROI alanına oranı. Cilt spekülaritesi
# nadiren %0.3'ü aşar; ekran/parlak kağıt lekesi tek parça hâlinde %1.5–3'e
# çıkar. Eşik ikisinin ortasına, %1.2'ye konur.
ESIK_BUYUK_PARLAMA = 0.012
KESKINLIK_BUYUK_PARLAMA = 220.0

# Yumuşaklık 0..1 (1 = tamamen yumuşak geçiş). 0.55 üstü ekran lehine.
ESIK_KENAR_YUMUSAK = 0.55
KESKINLIK_KENAR_YUMUSAK = 9.0

# Dinamik aralık (p99-p1)/255. Doğal sahne 0.60–0.95; ekran replay 0.30–0.55.
# KESKINLIK NEGATİF: burada DÜŞÜK değer saldırı lehinedir.
ESIK_DINAMIK_ARALIK = 0.58
KESKINLIK_DINAMIK_ARALIK = -11.0

# B/R oranı. Cilt ve cilt spekülaritesi sıcaktır (<1.0); panel beyaz noktası
# soğuk olduğu için yeniden çekimde 1.06 üstüne çıkar.
ESIK_MAVI_KAYMA = 1.06
KESKINLIK_MAVI_KAYMA = 26.0

# Bileşen ağırlıkları (toplamı 1.0). Geometri (büyük+yumuşak leke) ile
# radyometri (dar aralık + mavi kayma) yaklaşık eşit paylaşır.
AGIRLIK_BUYUK_PARLAMA = 0.30
AGIRLIK_KENAR_YUMUSAK = 0.22
AGIRLIK_DINAMIK_ARALIK = 0.26
AGIRLIK_MAVI_KAYMA = 0.22

# --- güven (confidence) sabitleri ------------------------------------------
GUVEN_YUZ_YOK = 0.4
# Ortalama parlaklık bu bandın dışına taştıkça ölçüm bozulur (0..1 ölçeğinde).
PARLAKLIK_ALT = 0.18
PARLAKLIK_UST = 0.82
GUVEN_ALT_SINIR = 0.05
GUVEN_UST_SINIR = 0.98
# Parlama hiç bulunamadığında geometri ölçümleri boştur; güven bir miktar düşer.
GUVEN_PARLAMA_YOK = 0.8
# Çözünürlük referansı: ROI kısa kenarı bu değerin altına düştükçe güven azalır.
REFERANS_KISA_KENAR = 128.0


def _roi_kutusu(bgr: np.ndarray, bbox: tuple[int, int, int, int] | None) -> tuple[int, int, int, int]:
    """Yüz kutusunu paylı biçimde kırpma dikdörtgenine çevirir; kutu yoksa tam kare."""
    yuk, gen = bgr.shape[:2]
    if bbox is None:
        return 0, 0, gen, yuk
    x, y, w, h = bbox
    dx, dy = int(w * YUZ_PAYI), int(h * YUZ_PAYI)
    x0 = max(0, x - dx)
    y0 = max(0, y - dy)
    x1 = min(gen, x + w + dx)
    y1 = min(yuk, y + h + dy)
    if x1 - x0 < MIN_ROI_KENAR or y1 - y0 < MIN_ROI_KENAR:
        return 0, 0, gen, yuk
    return x0, y0, x1, y1


def _olcekle(bgr: np.ndarray) -> np.ndarray:
    """Analiz için en uzun kenarı ANALIZ_MAKS_KENAR'a indirger (büyütme yapmaz)."""
    en_uzun = max(bgr.shape[:2])
    if en_uzun <= ANALIZ_MAKS_KENAR:
        return bgr
    olcek = ANALIZ_MAKS_KENAR / float(en_uzun)
    return cv2.resize(bgr, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)


def _isi_haritasi(maske: np.ndarray, roi_boyut: tuple[int, int], kutu: tuple[int, int, int, int],
                  tam_boyut: tuple[int, int]) -> np.ndarray:
    """Parlama maskesini yumuşatıp primary kare boyutunda 0..1 haritaya yerleştirir."""
    yuk, gen = tam_boyut
    harita = np.zeros((yuk, gen), dtype=np.float32)
    if maske.size == 0:
        return harita
    yumusak = maske.astype(np.float32)
    sigma = max(3.0, 0.03 * max(maske.shape))
    yumusak = cv2.GaussianBlur(yumusak, (0, 0), sigma)
    tepe = float(yumusak.max())
    if tepe > 1e-6:
        yumusak = yumusak / tepe
    roi_yuk, roi_gen = roi_boyut
    if (yumusak.shape[0], yumusak.shape[1]) != (roi_yuk, roi_gen):
        yumusak = cv2.resize(yumusak, (roi_gen, roi_yuk), interpolation=cv2.INTER_LINEAR)
    x0, y0, x1, y1 = kutu
    harita[y0:y1, x0:x1] = np.clip(yumusak, 0.0, 1.0)
    return harita


@kanal_kaydet
class SpecularChannel(BaseChannel):
    """Ekran/parlak kağıt parlaması ile cilt spekülaritesini ayırt eden kanal."""

    name = "parlama"
    requires_video = False
    default_weight = 1.0
    aciklama = (
        "HSV parlama maskesinin geometrisi (alan, en büyük bileşen, kenar "
        "yumuşaklığı) ile radyometrisi (dinamik aralık, histogram kırpılması, "
        "B/R renk sıcaklığı kayması) üzerinden ekran replay tespiti."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        tam_yuk, tam_gen = kare.yukseklik, kare.genislik
        kutu = _roi_kutusu(kare.bgr, kare.face_bbox)
        x0, y0, x1, y1 = kutu
        roi = kare.bgr[y0:y1, x0:x1]

        if roi.size == 0 or min(roi.shape[:2]) < MIN_ROI_KENAR:
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=["Analiz bölgesi çok küçük, parlama ölçümü yapılamadı."],
                metrics={"roi_kisa_kenar": float(min(roi.shape[:2]) if roi.size else 0)},
                attack_hint=SALDIRI_EKRAN_REPLAY,
                error="roi cok kucuk",
            )

        analiz = _olcekle(roi)
        hsv = cv2.cvtColor(analiz, cv2.COLOR_BGR2HSV)
        s_kanal = hsv[:, :, 1].astype(np.float32)
        v_kanal = hsv[:, :, 2].astype(np.float32)
        toplam_piksel = float(v_kanal.size)

        # --- 1) Parlama maskesi: parlak VE düşük doygunluklu ----------------
        v_yuzdelik = float(np.percentile(v_kanal, PARLAMA_YUZDELIK))
        v_esigi = max(v_yuzdelik, PARLAMA_V_TABAN)
        maske = ((v_kanal >= v_esigi) & (s_kanal < DOYGUNLUK_ESIGI)).astype(np.uint8)
        parlama_piksel = float(maske.sum())
        parlama_alan_orani = parlama_piksel / toplam_piksel

        # --- 2a) En büyük bağlı parlama bileşeni ----------------------------
        bilesen_sayisi = 0
        en_buyuk_piksel = 0.0
        if parlama_piksel > 0:
            etiket_sayisi, etiketler = cv2.connectedComponents(maske, connectivity=8)
            bilesen_sayisi = int(etiket_sayisi - 1)  # 0 = arka plan
            if bilesen_sayisi > 0:
                sayimlar = np.bincount(etiketler.ravel())
                sayimlar[0] = 0
                en_buyuk_piksel = float(sayimlar.max())
        en_buyuk_parlama_orani = en_buyuk_piksel / toplam_piksel
        en_buyuk_parlama_payi = en_buyuk_piksel / parlama_piksel if parlama_piksel > 0 else 0.0

        # --- 2b) Maske sınırındaki gradyan (kenar yumuşaklığı) --------------
        cekirdek = np.ones((3, 3), np.uint8)
        sinir = cv2.dilate(maske, cekirdek) - cv2.erode(maske, cekirdek)
        gx = cv2.Sobel(v_kanal, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(v_kanal, cv2.CV_32F, 0, 1, ksize=3)
        gradyan = cv2.magnitude(gx, gy) / SOBEL_KAZANC  # gri seviye / piksel
        sinir_piksel = float(sinir.sum())
        if sinir_piksel >= 1.0:
            kenar_gradyan = float(gradyan[sinir > 0].mean())
        else:
            kenar_gradyan = 0.0
        # 1 = tamamen yumuşak geçiş, 0 = keskin basamak
        parlama_kenar_yumusakligi = float(1.0 - np.clip(kenar_gradyan / KENAR_GRAD_DOYUM, 0.0, 1.0))
        kenar_guvenilirligi = float(np.clip(sinir_piksel / MIN_SINIR_PIKSEL, 0.0, 1.0))

        # --- 2c) Dinamik aralık ve histogram kırpılması ---------------------
        p1, p99 = np.percentile(v_kanal, [1.0, 99.0])
        dinamik_aralik = float((p99 - p1) / 255.0)
        hist_kirpilma = float(
            (np.count_nonzero(v_kanal >= 254.0) + np.count_nonzero(v_kanal <= 1.0)) / toplam_piksel
        )

        # --- 2d) Renk sıcaklığı kayması (B/R) -------------------------------
        b_kanal = analiz[:, :, 0].astype(np.float32)
        r_kanal = analiz[:, :, 2].astype(np.float32)
        if parlama_piksel >= MIN_PARLAMA_PIKSEL:
            secim = maske > 0
            olcum_bolgesi_parlama = 1.0
        else:
            # Parlama yoksa en parlak %10 üzerinden ölç: yeniden çekimin beyaz
            # noktası kayması sahnenin tamamına işler.
            secim = v_kanal >= float(np.percentile(v_kanal, 90.0))
            olcum_bolgesi_parlama = 0.0
        b_ort = float(b_kanal[secim].mean()) if np.any(secim) else float(b_kanal.mean())
        r_ort = float(r_kanal[secim].mean()) if np.any(secim) else float(r_kanal.mean())
        renk_sicakligi_kaymasi = float(b_ort / max(r_ort, 1e-3))

        # --- 3) Sigmoid bileşenleri ve ağırlıklı ortalama -------------------
        skor_buyuk_parlama = sigmoid_esik(
            en_buyuk_parlama_orani, ESIK_BUYUK_PARLAMA, KESKINLIK_BUYUK_PARLAMA
        )
        skor_kenar_yumusak = sigmoid_esik(
            parlama_kenar_yumusakligi, ESIK_KENAR_YUMUSAK, KESKINLIK_KENAR_YUMUSAK
        )
        skor_dinamik_aralik = sigmoid_esik(
            dinamik_aralik, ESIK_DINAMIK_ARALIK, KESKINLIK_DINAMIK_ARALIK
        )
        skor_mavi_kayma = sigmoid_esik(
            renk_sicakligi_kaymasi, ESIK_MAVI_KAYMA, KESKINLIK_MAVI_KAYMA
        )

        # Yumuşaklık bileşeni yalnızca ölçülebilir bir sınır bandı varsa sayılır;
        # ayrıca büyük leke yoksa yumuşaklık tek başına saldırı kanıtı değildir.
        yumusak_agirlik = AGIRLIK_KENAR_YUMUSAK * kenar_guvenilirligi
        agirliklar = np.array(
            [AGIRLIK_BUYUK_PARLAMA, yumusak_agirlik, AGIRLIK_DINAMIK_ARALIK, AGIRLIK_MAVI_KAYMA],
            dtype=np.float64,
        )
        skorlar = np.array(
            [skor_buyuk_parlama, skor_kenar_yumusak, skor_dinamik_aralik, skor_mavi_kayma],
            dtype=np.float64,
        )
        attack_score = float((agirliklar * skorlar).sum() / max(agirliklar.sum(), 1e-6))

        # --- 4) Isı haritası: yumuşatılmış parlama maskesi ------------------
        harita = _isi_haritasi(maske, (y1 - y0, x1 - x0), kutu, (tam_yuk, tam_gen))

        # --- 5) Güven -------------------------------------------------------
        guven = 1.0 if kare.face_bbox is not None else GUVEN_YUZ_YOK
        ort_parlaklik = float(v_kanal.mean() / 255.0)
        if ort_parlaklik < PARLAKLIK_ALT:
            guven *= float(np.clip(ort_parlaklik / PARLAKLIK_ALT, 0.25, 1.0))
        elif ort_parlaklik > PARLAKLIK_UST:
            guven *= float(np.clip((1.0 - ort_parlaklik) / (1.0 - PARLAKLIK_UST), 0.25, 1.0))
        kisa_kenar = float(min(roi.shape[:2]))
        guven *= float(np.clip(kisa_kenar / REFERANS_KISA_KENAR, 0.4, 1.0))
        if parlama_piksel < MIN_PARLAMA_PIKSEL:
            guven *= GUVEN_PARLAMA_YOK
        guven = float(np.clip(guven, GUVEN_ALT_SINIR, GUVEN_UST_SINIR))

        # --- 6) Kanıt cümleleri --------------------------------------------
        kanit: list[str] = []
        if skor_buyuk_parlama >= 0.5:
            kanit.append(
                f"En büyük parlama lekesi bölgenin %{en_buyuk_parlama_orani * 100:.2f}'ini kaplıyor "
                f"(cilt spekülaritesi için beklenen üst sınır %{ESIK_BUYUK_PARLAMA * 100:.1f})."
            )
        else:
            kanit.append(
                f"Parlama alanı %{parlama_alan_orani * 100:.2f}, {bilesen_sayisi} küçük bileşene "
                f"dağılmış; en büyüğü %{en_buyuk_parlama_orani * 100:.2f} — cilt spekülaritesi profili."
            )
        if kenar_guvenilirligi > 0.3:
            kanit.append(
                f"Parlama sınırındaki gradyan {kenar_gradyan:.1f} gri/px "
                f"(yumuşaklık {parlama_kenar_yumusakligi:.2f}); "
                + ("ekran örtücü parlaması gibi yumuşak." if skor_kenar_yumusak >= 0.5 else "keskin, cilt lehine.")
            )
        kanit.append(
            f"Dinamik aralık {dinamik_aralik:.2f}, B/R renk oranı {renk_sicakligi_kaymasi:.3f}, "
            f"histogram kırpılması %{hist_kirpilma * 100:.2f}."
        )

        olcumler = {
            "parlama_alan_orani": parlama_alan_orani,
            "en_buyuk_parlama_orani": en_buyuk_parlama_orani,
            "en_buyuk_parlama_payi": en_buyuk_parlama_payi,
            "parlama_bilesen_sayisi": float(bilesen_sayisi),
            "parlama_kenar_yumusakligi": parlama_kenar_yumusakligi,
            "kenar_gradyan_gri_px": kenar_gradyan,
            "kenar_guvenilirligi": kenar_guvenilirligi,
            "dinamik_aralik": dinamik_aralik,
            "hist_kirpilma": hist_kirpilma,
            "renk_sicakligi_kaymasi": renk_sicakligi_kaymasi,
            "olcum_bolgesi_parlama": olcum_bolgesi_parlama,
            "v_esigi": v_esigi,
            "v_yuzdelik97": v_yuzdelik,
            "ort_parlaklik": ort_parlaklik,
            "roi_kisa_kenar": kisa_kenar,
            "skor_buyuk_parlama": skor_buyuk_parlama,
            "skor_kenar_yumusak": skor_kenar_yumusak,
            "skor_dinamik_aralik": skor_dinamik_aralik,
            "skor_mavi_kayma": skor_mavi_kayma,
        }

        return ChannelResult(
            name=self.name,
            attack_score=attack_score,
            confidence=guven,
            evidence=kanit,
            metrics=olcumler,
            heatmap=harita,
            attack_hint=SALDIRI_EKRAN_REPLAY,
        )
