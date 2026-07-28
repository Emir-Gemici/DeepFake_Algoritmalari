"""
rPPG canlılık kanalı — POS ve CHROM ile uzaktan nabız tespiti.

Fiziksel gerekçe
----------------
Kalp atışı her sistolde deri altı kılcal yatağının kan hacmini değiştirir.
Oksihemoglobinin soğurma katsayısı yeşil bantta (~520-580 nm) kırmızı ve
maviye göre belirgin biçimde yüksektir; bu yüzden ciltten yansıyan ışığın
yeşil bileşeni kalp döngüsüyle uyumlu, tepe-tepe genliği tipik olarak
%0.3-1 mertebesinde zayıf ve *periyodik* bir dalgalanma gösterir
(fotopletismografi — PPG). Bu dalgalanma 0.7-4.0 Hz (42-240 bpm)
fizyolojik bandındadır.

Sunum saldırılarında bu sinyal YOKTUR:
  * LCD/OLED ekrandan replay: panel kendi ışığını üretir, kan hacmi
    modülasyonu taşımaz; kalan dalgalanma panel yenileme/parlaklık
    gürültüsüdür ve fizyolojik bantta tutarlı bir tepe vermez.
  * Basılı poster/fotoğraf: mürekkep yansıması zamanla sabittir.
  * Silikon/lateks maske ve 3D baskı kafa: kılcal dolaşım yoktur.
Dolayısıyla "fizyolojik bantta güçlü, harmoniği olan periyodik sinyal"
canlılık lehine; sinyalin yokluğu saldırı lehine kanıttır.

Yöntem dayanağı
---------------
* Wang, den Brinker, Stuijk, de Haan, "Algorithmic Principles of Remote
  PPG", IEEE TBME 64(7), 2017 — POS (Plane-Orthogonal-to-Skin):
  zamansal ortalamasına bölünmüş C=[R,G,B] üzerinde S1=G-B, S2=G+B-2R
  düzlem izdüşümleri alınır ve h = S1 + (std(S1)/std(S2))*S2 ile
  hareket/aydınlatma kaynaklı ortak bileşen bastırılır.
* de Haan & Jeanne, "Robust Pulse Rate from Chrominance-Based rPPG",
  IEEE TBME 60(10), 2013 — CHROM: Xs=3R-2G, Ys=1.5R+G-1.5B kromatik
  eksenleri, alpha=std(Xs)/std(Ys) ile s=Xs-alpha*Ys standart cilt tonu
  varsayımı altında speküler (beyaz) bileşeni yok eder.
İki yöntem bağımsız izdüşümlerdir; gerçek bir nabız varsa AYNI frekansı
bulmaları beklenir. Farklı bpm bulmaları ölçümün güvenilmez olduğunun
işaretidir ve `confidence` düşürülerek raporlanır.

Dürüstlük notu
--------------
rPPG kısa kayıtta kanıt üretemez: 0.7 Hz'lik alt sınırı çözebilmek için
saniyeler mertebesinde gözlem gerekir. 30 kareden az girdide kanal
`confidence=0.0` döner ve füzyondan kendini çıkarır — uydurma skor
üretmez.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import sigmoid_esik
from ..types import SALDIRI_EKRAN_REPLAY, AnalysisContext, ChannelResult, Frame

# --- fizyolojik bant -------------------------------------------------------
# 0.7 Hz = 42 bpm (dinlenme bradikardi sınırı), 4.0 Hz = 240 bpm (üst fizyolojik sınır).
BANT_ALT_HZ = 0.7
BANT_UST_HZ = 4.0

# Tepe ve 1. harmonik için ± yarı bant. Nabız tam periyodik olmadığından
# (solunum aritmisi) enerji tek bine oturmaz; 0.2 Hz = ±12 bpm makul yayılma.
HARMONIK_YARI_BANT_HZ = 0.2

# Detrend: 1 saniyelik hareketli ortalama çıkarılır. Bu, ~0.5 Hz altındaki
# aydınlatma sürüklenmesini bastırır, 1-1.5 Hz'lik nabız bandını (kazanç ~1.1)
# neredeyse bozmadan geçirir.
DETREND_PENCERE_SN = 1.0

# --- ölçüm koşulu eşikleri -------------------------------------------------
# 30 kare @25 fps = 1.2 s: 0.7 Hz'i ancak tek periyot görecek kadar. Altında
# spektral tahmin anlamsız -> confidence 0.
MIN_KARE = 30
# 60 kare (~2.4 s) itibarıyla bantta yeterli frekans çözünürlüğü oluşur.
IYI_KARE = 60
# Bantta en az bu kadar FFT bini olmalı; daha azı tepe/gürültü ayrımını olanaksız kılar.
MIN_BANT_BIN = 4
# ROI toplam alanı: bu değerin altında piksel ortalamasının kuantizasyon
# gürültüsü (~1/sqrt(N) LSB) nabız genliğini (%0.5) örter.
MIN_ROI_PIKSEL = 600
# ROI'de kare başına ortalama |fark|/255 bu seviyeye ulaşınca hareket
# artefaktı nabızla aynı bantta enerji üretir -> güven düşer.
HAREKET_DOYUM = 0.05

# --- skor eşikleri ---------------------------------------------------------
# Bant SNR eşiği. Gerçek yüzte (yeterli süre + sabit poz) tipik olarak
# > 6 dB ölçülür; nabızsız (ekran/baskı) kayıtta tepe seçimi argmax ile
# yapıldığı için beklenen değer 1-3 dB civarında kalır. Eşik ikisinin
# arasına, 4.5 dB'ye kurulur.
SNR_CANLI_ESIK_DB = 4.5
# 1 dB'lik fark skoru ~0.14 oynatır; 3 dB'lik ayrım net karar verir.
SNR_KESKINLIK = 0.60
# POS ve CHROM aynı nabzı buluyorsa fark birkaç bpm'dir. 12 bpm üstü fark
# "iki izdüşüm de gürültüden farklı tepe seçti" demektir.
BPM_UYUMSUZLUK_ESIK_BPM = 12.0
BPM_UYUMSUZLUK_KESKINLIK = 0.22
# Skorun ağırlıklı payı: birincil kanıt SNR, ikincil kanıt yöntem uyumu.
SNR_AGIRLIK = 0.80
# Güven cezasında kullanılan uyum ölçeği (bpm): exp(-fark/olcek).
UYUM_OLCEK_BPM = 10.0

# SNR sayısal taşmasını engellemek için kırpma sınırları (dB).
SNR_ALT_SINIR_DB = -20.0
SNR_UST_SINIR_DB = 30.0

# --- ROI oranları (landmark YOK, yüz kutusuna göre sabit oranlar) ----------
# Alın ve yanaklar: kılcal yatağın yoğun, kıl/gölge artefaktının az olduğu,
# ifade hareketinden (ağız, göz kırpma) en az etkilenen bölgeler.
ROI_ORANLARI: tuple[tuple[str, float, float, float, float], ...] = (
    ("alin", 0.26, 0.74, 0.08, 0.25),
    ("sol_yanak", 0.10, 0.33, 0.45, 0.72),
    ("sag_yanak", 0.67, 0.90, 0.45, 0.72),
)

EPS = 1e-12


# --- yardımcılar -----------------------------------------------------------
def _kirp_dikdortgen(
    bbox: tuple[int, int, int, int],
    oranlar: tuple[float, float, float, float],
    yukseklik: int,
    genislik: int,
) -> tuple[int, int, int, int] | None:
    """Yüz kutusundaki oransal bölgeyi kare sınırlarına kırpar."""
    x, y, w, h = bbox
    ox0, ox1, oy0, oy1 = oranlar
    x0 = int(round(x + w * ox0))
    x1 = int(round(x + w * ox1))
    y0 = int(round(y + h * oy0))
    y1 = int(round(y + h * oy1))
    x0 = max(0, min(genislik, x0))
    x1 = max(0, min(genislik, x1))
    y0 = max(0, min(yukseklik, y0))
    y1 = max(0, min(yukseklik, y1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def _roi_listesi(
    bbox: tuple[int, int, int, int], yukseklik: int, genislik: int
) -> list[tuple[int, int, int, int]]:
    kutular = []
    for _ad, ox0, ox1, oy0, oy1 in ROI_ORANLARI:
        kutu = _kirp_dikdortgen(bbox, (ox0, ox1, oy0, oy1), yukseklik, genislik)
        if kutu is not None:
            kutular.append(kutu)
    return kutular


def _roi_zaman_serisi(
    kareler: list[Frame], yedek_bbox: tuple[int, int, int, int]
) -> tuple[np.ndarray, float]:
    """
    Her karede ROI'lerin alanla ağırlıklı R,G,B ortalamasını üretir.

    Dönüş: (N,3) float64 dizi [R,G,B] ve ortalama ROI piksel sayısı.
    """
    seri: list[np.ndarray] = []
    alanlar: list[int] = []
    for kare in kareler:
        bbox = kare.face_bbox if kare.face_bbox is not None else yedek_bbox
        kutular = _roi_listesi(bbox, kare.yukseklik, kare.genislik)
        toplam = np.zeros(3, dtype=np.float64)
        alan = 0
        for x0, y0, x1, y1 in kutular:
            blok = kare.bgr[y0:y1, x0:x1]
            n = int(blok.shape[0]) * int(blok.shape[1])
            if n == 0:
                continue
            b, g, r = (float(v) for v in blok.mean(axis=(0, 1)))
            toplam += np.array([r, g, b], dtype=np.float64) * n
            alan += n
        if alan == 0:
            continue
        seri.append(toplam / alan)
        alanlar.append(alan)
    if not seri:
        return np.zeros((0, 3), dtype=np.float64), 0.0
    return np.asarray(seri, dtype=np.float64), float(np.mean(alanlar))


def _hareket_seviyesi(
    kareler: list[Frame], yedek_bbox: tuple[int, int, int, int]
) -> float:
    """Yüz kutusundaki ardışık kare farkının ortalaması (0..1)."""
    kucukler: list[np.ndarray] = []
    for kare in kareler:
        bbox = kare.face_bbox if kare.face_bbox is not None else yedek_bbox
        kutu = _kirp_dikdortgen(bbox, (0.0, 1.0, 0.0, 1.0), kare.yukseklik, kare.genislik)
        if kutu is None:
            continue
        x0, y0, x1, y1 = kutu
        gri_blok = cv2.cvtColor(kare.bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        kucukler.append(
            cv2.resize(gri_blok, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        )
    if len(kucukler) < 2:
        return 0.0
    farklar = [
        float(np.mean(np.abs(kucukler[i] - kucukler[i - 1]))) for i in range(1, len(kucukler))
    ]
    return float(np.mean(farklar)) / 255.0


def _pos_sinyali(rgb_norm: np.ndarray) -> np.ndarray:
    """POS (Wang 2017): S1=G-B, S2=G+B-2R, h = S1 + (std S1/std S2)*S2."""
    r, g, b = rgb_norm[:, 0], rgb_norm[:, 1], rgb_norm[:, 2]
    s1 = g - b
    s2 = g + b - 2.0 * r
    std2 = float(np.std(s2))
    alfa = float(np.std(s1)) / std2 if std2 > EPS else 0.0
    return s1 + alfa * s2


def _chrom_sinyali(rgb_norm: np.ndarray) -> np.ndarray:
    """CHROM (de Haan 2013): Xs=3R-2G, Ys=1.5R+G-1.5B, s = Xs - (std Xs/std Ys)*Ys."""
    r, g, b = rgb_norm[:, 0], rgb_norm[:, 1], rgb_norm[:, 2]
    xs = 3.0 * r - 2.0 * g
    ys = 1.5 * r + g - 1.5 * b
    stdy = float(np.std(ys))
    alfa = float(np.std(xs)) / stdy if stdy > EPS else 0.0
    return xs - alfa * ys


def _spektrum(sinyal: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Detrend + Hanning + rfft -> (frekans_hz, guc)."""
    n = int(sinyal.size)
    if n < 8:
        return None
    pencere = int(round(fps * DETREND_PENCERE_SN))
    if 3 <= pencere < n:
        sinyal = sinyal - uniform_filter1d(sinyal, size=pencere, mode="nearest")
    else:
        sinyal = sinyal - float(np.mean(sinyal))
    std = float(np.std(sinyal))
    if std < EPS:
        return None
    sinyal = (sinyal / std) * np.hanning(n)
    tayf = np.fft.rfft(sinyal)
    guc = (tayf.real**2 + tayf.imag**2).astype(np.float64)
    frekans = np.fft.rfftfreq(n, d=1.0 / fps)
    return frekans, guc


def _bant_tepesi(frekans: np.ndarray, guc: np.ndarray) -> tuple[float, int] | None:
    """
    Fizyolojik bantta en güçlü tepe. Parabolik enterpolasyonla bin altı
    çözünürlük sağlanır (log-güç üzerinde 3 noktalı parabol tepesi).
    """
    bant = (frekans >= BANT_ALT_HZ) & (frekans <= BANT_UST_HZ)
    idx = np.flatnonzero(bant)
    if idx.size == 0:
        return None
    j = int(idx[int(np.argmax(guc[idx]))])
    f_tepe = float(frekans[j])
    if 0 < j < guc.size - 1:
        a, b, c = np.log(guc[j - 1 : j + 2] + EPS)
        payda = a - 2.0 * b + c
        if abs(payda) > 1e-9:
            delta = float(np.clip(0.5 * (a - c) / payda, -0.5, 0.5))
            df = float(frekans[1] - frekans[0])
            f_tepe = float(frekans[j]) + delta * df
    f_tepe = float(np.clip(f_tepe, BANT_ALT_HZ, BANT_UST_HZ))
    return f_tepe, j


def _snr_db(frekans: np.ndarray, guc: np.ndarray, f_tepe: float) -> float:
    """
    Tepe ±0.2 Hz ve 1. harmonik ±0.2 Hz sinyal, bandın kalanı gürültü kabul
    edilerek hesaplanan dB cinsinden bant SNR'ı (de Haan 2013 ölçütü).
    """
    bant = (frekans >= BANT_ALT_HZ) & (frekans <= BANT_UST_HZ)
    sinyal_maske = (np.abs(frekans - f_tepe) <= HARMONIK_YARI_BANT_HZ) | (
        np.abs(frekans - 2.0 * f_tepe) <= HARMONIK_YARI_BANT_HZ
    )
    sinyal = float(np.sum(guc[bant & sinyal_maske]))
    gurultu = float(np.sum(guc[bant & ~sinyal_maske]))
    if gurultu <= EPS:
        return SNR_UST_SINIR_DB
    if sinyal <= EPS:
        return SNR_ALT_SINIR_DB
    return float(np.clip(10.0 * np.log10(sinyal / gurultu), SNR_ALT_SINIR_DB, SNR_UST_SINIR_DB))


def _yontem_olc(sinyal: np.ndarray, fps: float) -> tuple[float, float, float] | None:
    """Tek bir rPPG sinyalinden (bpm, snr_db, sinyal_kalitesi) üretir."""
    cikti = _spektrum(sinyal, fps)
    if cikti is None:
        return None
    frekans, guc = cikti
    tepe = _bant_tepesi(frekans, guc)
    if tepe is None:
        return None
    f_tepe, j = tepe
    bant = (frekans >= BANT_ALT_HZ) & (frekans <= BANT_UST_HZ)
    bant_guc = float(np.sum(guc[bant]))
    kalite = float(guc[j] / bant_guc) if bant_guc > EPS else 0.0
    return f_tepe * 60.0, _snr_db(frekans, guc, f_tepe), kalite


def _roi_isi_haritasi(kare: Frame, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Ölçümün alındığı ROI maskesi (yumuşatılmış, 0..1)."""
    harita = np.zeros((kare.yukseklik, kare.genislik), dtype=np.float32)
    for x0, y0, x1, y1 in _roi_listesi(bbox, kare.yukseklik, kare.genislik):
        harita[y0:y1, x0:x1] = 1.0
    cekirdek = max(3, (min(kare.yukseklik, kare.genislik) // 40) * 2 + 1)
    harita = cv2.GaussianBlur(harita, (cekirdek, cekirdek), 0)
    return np.clip(harita, 0.0, 1.0).astype(np.float32)


def _bos_sonuc(sebep: str, kanit: list[str], olcumler: dict[str, float]) -> ChannelResult:
    """Ölçüm koşulu sağlanmadığında: skor yok, güven yok (füzyon dışı)."""
    temel = {"nabiz_bpm": 0.0, "snr_db": 0.0, "olculebilir": 0.0}
    temel.update(olcumler)
    return ChannelResult(
        name="rppg",
        attack_score=0.0,
        confidence=0.0,
        evidence=kanit,
        metrics=temel,
        attack_hint=None,
        error=sebep,
    )


@kanal_kaydet
class RppgChannel(BaseChannel):
    """POS + CHROM ile uzaktan nabız ölçümü; nabız yoksa sunum saldırısı kanıtı."""

    name = "rppg"
    requires_video = True
    default_weight = 1.4
    aciklama = (
        "Alın ve yanaklardan alınan renk zaman serisinde POS ve CHROM "
        "izdüşümleriyle 0.7-4.0 Hz nabız sinyali aranır; sinyalin yokluğu "
        "ekran replay / baskı / maske lehine kanıttır."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kareler = ctx.frames
        kare_sayisi = len(kareler)
        fps = float(ctx.fps)

        # --- ölçüm koşulu denetimleri (dürüstlük: koşul yoksa kanıt da yok) ---
        if fps <= 0.0:
            return _bos_sonuc(
                "fps bilinmiyor",
                ["Kare hızı bilinmediği için nabız frekansı ölçülemedi."],
                {"kare_sayisi": float(kare_sayisi), "fps": 0.0},
            )

        yedek_bbox = ctx.primary.face_bbox
        if yedek_bbox is None:
            return _bos_sonuc(
                "yuz bulunamadi",
                ["Yüz kutusu bulunamadığı için cilt ROI'si tanımlanamadı."],
                {"kare_sayisi": float(kare_sayisi), "fps": fps},
            )

        if kare_sayisi < MIN_KARE:
            return _bos_sonuc(
                "yetersiz kare",
                [
                    f"Yalnızca {kare_sayisi} kare var ({kare_sayisi / fps:.1f} sn); "
                    f"rPPG için en az {MIN_KARE} kare gerekir, kanal karardan çıkarıldı."
                ],
                {"kare_sayisi": float(kare_sayisi), "fps": fps, "sure_sn": kare_sayisi / fps},
            )

        # --- ROI zaman serisi ---
        seri, roi_piksel = _roi_zaman_serisi(kareler, yedek_bbox)
        if seri.shape[0] < MIN_KARE:
            return _bos_sonuc(
                "gecerli ROI karesi yetersiz",
                [f"Geçerli ROI çıkarılabilen kare sayısı {seri.shape[0]}; ölçüm yapılamadı."],
                {"kare_sayisi": float(kare_sayisi), "fps": fps, "roi_piksel": roi_piksel},
            )

        ortalama = seri.mean(axis=0)
        if float(np.min(ortalama)) < 1.0:
            return _bos_sonuc(
                "ROI aydinlatmasi yetersiz",
                ["ROI ortalama parlaklığı sıfıra yakın; renk oranı hesaplanamadı."],
                {"kare_sayisi": float(kare_sayisi), "fps": fps, "roi_piksel": roi_piksel},
            )

        # Her kanal kendi zamansal ortalamasına bölünür (POS ve CHROM ön koşulu):
        # bu, sabit cilt tonunu ve kamera kazancını normalize eder.
        rgb_norm = seri / ortalama

        pos = _yontem_olc(_pos_sinyali(rgb_norm), fps)
        chrom = _yontem_olc(_chrom_sinyali(rgb_norm), fps)
        if pos is None and chrom is None:
            return _bos_sonuc(
                "sinyal sabit",
                ["Renk zaman serisi tamamen sabit; periyodik bileşen yok."],
                {"kare_sayisi": float(kare_sayisi), "fps": fps, "roi_piksel": roi_piksel},
            )

        # Bantta yeterli frekans çözünürlüğü var mı?
        frekans_ekseni = np.fft.rfftfreq(seri.shape[0], d=1.0 / fps)
        bant_bin = int(np.count_nonzero((frekans_ekseni >= BANT_ALT_HZ) & (frekans_ekseni <= BANT_UST_HZ)))

        pos_bpm, pos_snr, pos_kalite = pos if pos is not None else (0.0, SNR_ALT_SINIR_DB, 0.0)
        chrom_bpm, chrom_snr, chrom_kalite = (
            chrom if chrom is not None else (0.0, SNR_ALT_SINIR_DB, 0.0)
        )

        # İki bağımsız izdüşümden GÜÇLÜ olanı birincil kabul edilir: canlılık
        # kanıtı arıyoruz, tek bir izdüşümün başarısızlığı saldırı kanıtı değildir.
        if pos_snr >= chrom_snr:
            nabiz_bpm, snr_db, kalite, birincil = pos_bpm, pos_snr, pos_kalite, 0.0
        else:
            nabiz_bpm, snr_db, kalite, birincil = chrom_bpm, chrom_snr, chrom_kalite, 1.0

        bpm_farki = (
            abs(pos_bpm - chrom_bpm) if (pos is not None and chrom is not None) else 60.0
        )
        hareket = _hareket_seviyesi(kareler, yedek_bbox)

        # --- saldırı skoru: canlılığın TERSİ ---
        # sigmoid_esik artan girdiyle artar. Skorun SNR düştükçe artması için
        # girdiye -snr_db, eşiğe -SNR_CANLI_ESIK_DB verilir: snr_db == eşikte 0.5,
        # snr_db küçüldükçe (nabız kanıtı zayıfladıkça) skor 1'e gider.
        snr_skoru = sigmoid_esik(-snr_db, -SNR_CANLI_ESIK_DB, SNR_KESKINLIK)
        # İkincil kanıt: iki izdüşüm farklı frekans buluyorsa ortada nabız değil
        # gürültü tepesi vardır.
        uyumsuzluk_skoru = sigmoid_esik(
            bpm_farki, BPM_UYUMSUZLUK_ESIK_BPM, BPM_UYUMSUZLUK_KESKINLIK
        )
        attack_score = SNR_AGIRLIK * snr_skoru + (1.0 - SNR_AGIRLIK) * uyumsuzluk_skoru

        # --- güven: yalnızca ÖLÇÜM KOŞULUNA bağlı (skorun kendisine değil) ---
        if kare_sayisi < IYI_KARE:
            guven = 0.4 + 0.3 * (kare_sayisi - MIN_KARE) / float(IYI_KARE - MIN_KARE)
        else:
            sure = seri.shape[0] / fps
            guven = float(np.clip(0.70 + 0.25 * (sure - 2.0) / 4.0, 0.70, 0.95))
        # Yöntem uyuşmazlığı ölçümü belirsizleştirir (en fazla yarıya düşürür).
        guven *= 0.5 + 0.5 * float(np.exp(-bpm_farki / UYUM_OLCEK_BPM))
        # Aşırı hareket nabızla aynı bantta artefakt üretir.
        guven *= 1.0 - 0.6 * float(np.clip(hareket / HAREKET_DOYUM, 0.0, 1.0))
        # Küçük ROI -> renk ortalaması kuantizasyon gürültüsüne boğulur.
        if roi_piksel < MIN_ROI_PIKSEL:
            guven *= float(np.clip(roi_piksel / MIN_ROI_PIKSEL, 0.15, 1.0))
        # Bantta çok az bin varsa tepe/gürültü ayrımı güvenilmez.
        if bant_bin < MIN_BANT_BIN:
            guven *= 0.35
        guven = float(np.clip(guven, 0.0, 0.95))

        # --- kanıt cümleleri ---
        if snr_db >= SNR_CANLI_ESIK_DB:
            kanit = [
                f"Cilt ROI'sinde {nabiz_bpm:.0f} bpm ({nabiz_bpm / 60.0:.2f} Hz) nabız "
                f"tepesi bulundu, bant SNR {snr_db:.1f} dB — canlılık lehine.",
                f"POS {pos_bpm:.0f} bpm, CHROM {chrom_bpm:.0f} bpm; fark {bpm_farki:.1f} bpm.",
            ]
        else:
            kanit = [
                f"0.7-4.0 Hz bandında anlamlı nabız yok: en güçlü tepe {nabiz_bpm:.0f} bpm "
                f"ama bant SNR yalnızca {snr_db:.1f} dB (canlı eşiği {SNR_CANLI_ESIK_DB:.1f} dB).",
                f"POS {pos_bpm:.0f} bpm ile CHROM {chrom_bpm:.0f} bpm arasında {bpm_farki:.1f} bpm fark var.",
            ]
        if kare_sayisi < IYI_KARE:
            kanit.append(
                f"Kayıt yalnızca {seri.shape[0] / fps:.1f} sn ({kare_sayisi} kare); "
                "rPPG kanıtı sınırlı güvenle raporlandı."
            )

        olcumler = {
            "nabiz_bpm": float(nabiz_bpm),
            "snr_db": float(snr_db),
            "pos_bpm": float(pos_bpm),
            "chrom_bpm": float(chrom_bpm),
            "pos_snr_db": float(pos_snr),
            "chrom_snr_db": float(chrom_snr),
            "pos_chrom_uyum": float(bpm_farki),
            "sinyal_kalitesi": float(kalite),
            "birincil_yontem_chrom": float(birincil),
            "kare_sayisi": float(kare_sayisi),
            "gecerli_kare": float(seri.shape[0]),
            "fps": float(fps),
            "sure_sn": float(seri.shape[0] / fps),
            "bant_bin_sayisi": float(bant_bin),
            "roi_piksel": float(roi_piksel),
            "hareket_seviyesi": float(hareket),
            "snr_skoru": float(snr_skoru),
            "uyumsuzluk_skoru": float(uyumsuzluk_skoru),
            "olculebilir": 1.0,
        }

        return ChannelResult(
            name=self.name,
            attack_score=attack_score,
            confidence=guven,
            evidence=kanit[:3],
            metrics=olcumler,
            heatmap=_roi_isi_haritasi(ctx.primary, yedek_bbox),
            attack_hint=SALDIRI_EKRAN_REPLAY,
        )
