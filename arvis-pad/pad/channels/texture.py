"""
Renk-doku analizi kanalı — LBP (Local Binary Patterns) + renk uzayı istatistikleri.

Fiziksel gerekçe
----------------
Canlı bir yüz, kameraya doğrudan yansıyan ciltten gelir: gözenekler, ince
tüyler, ter/yağ filmi ve sensör gürültüsü piksel ölçeğinde YÜKSEK FREKANSLI,
YÖNSÜZ ve DÜZENSİZ bir mikro-doku üretir. Sunum saldırısında görüntü iki kez
yakalanır (ekran/kağıt -> kamera). Bu ikinci yakalamada:

  1. Optik alçak-geçiren etki + yeniden örnekleme cilt mikro-dokusunu siler;
     yerel komşuluklar tekdüzeleşir, LBP kodları "düz" kutulara yığılır ve
     histogram entropisi düşer.
  2. Baskı süreci (CMYK yarım ton, mürekkep emilimi) ve ekran panelleri renk
     gamutunu daraltır: doygunluk (S) ve parlaklık (V) dağılımının standart
     sapması küçülür, kroma düzlemindeki (Cb, Cr) yayılım daralır.
  3. Kağıt lifi / panel matrisi kendi dokusunu ekler; bu doku ciltten farklı
     olarak DÜZENLİ olduğu için LBP'nin "uniform" olmayan (rastgele) kutularını
     beslemez, aksine entropiyi daha da düşürür.

Bu üç etkiyi ayrı ayrı ölçüp ağırlıklı birleştiriyoruz.

Literatür dayanağı
------------------
Boulkenafet, Komulainen, Hadid — "Face Spoofing Detection Using Colour Texture
Analysis", IEEE TIFS 11(8), 2016. Yazarlar gri seviye yerine HSV ve YCbCr
kanallarında hesaplanan LBP histogramlarının ayırt ediciliğini gösterir; kroma
kanalları (Cb, Cr) yeniden yakalamaya parlaklıktan daha duyarlıdır.
Ojala, Pietikäinen, Mäenpää — "Multiresolution Gray-Scale and Rotation
Invariant Texture Classification with LBP", IEEE TPAMI 24(7), 2002:
uniform pattern (<=2 bit geçişi) tanımı ve 59 kutulu histogram buradan gelir.
Tan & Triggs — "Enhanced Local Texture Feature Sets" (2010): gürültüye karşı
karşılaştırmaya küçük bir tolerans eklenmesi (LTP fikri) buradan alınmıştır.

Not: eğitilmiş sınıflandırıcı (SVM) yerine, öznitelikler adlandırılmış fiziksel
eşiklerle sigmoid'e sokulup ağırlıklı ortalanır — eğitim verisi gerektirmez.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, normalize01, sigmoid_esik
from ..types import SALDIRI_BASKI, AnalysisContext, ChannelResult, Frame

# --- geometri / ölçekleme --------------------------------------------------
# Yüz kutusunun dışına biraz pay: çene-alın sınırındaki cilt dokusu da girsin.
YUZ_PAY = 0.05
# LBP ölçek bağımlıdır; tüm girdileri sabit boyuta getirerek eşikleri
# çözünürlükten bağımsız kılıyoruz. 128x128 -> ~16k piksel, 59 kutu için yeterli.
ANALIZ_BOYUT = 128

# --- LBP parametreleri -----------------------------------------------------
LBP_P = 8  # komşu sayısı; 8 -> 256 kod -> 58 uniform + 1 artık = 59 kutu
LBP_YARICAPLAR = (1, 2)  # çok çözünürlüklü: R=1 gözenek ölçeği, R=2 kırışık ölçeği
# Karşılaştırma toleransı (gri seviye). Saf LBP kontrast-değişmezdir: tamamen
# bulanık bir bölgede bile 1 birimlik gürültü zengin kod üretir ve bulanıklığı
# gizler. ±3 seviyelik ölü bant, "anlamlı gradyan yok" durumunu gerçekten düz
# koda (0) taşır; 8 bit sensör gürültüsünün tipik sigması 1-2 seviyedir.
LBP_TOLERANS = 3.0

# --- öznitelik eşikleri ----------------------------------------------------
# Tüm eşikler sentetik canlı/baskı çiftleri ve tipik cilt istatistikleriyle
# kalibre edildi; sigmoid_esik(esik) noktasında skor 0.5 verir.

# (1) Normalize LBP entropisi (0..1; log2(59)'a bölünmüş).
#     AMPİRİK KALİBRASYON: bu metrik pratikte doyar — saf gürültü (maksimum doku)
#     bile ~0.65 verir, cilt benzeri doku ~0.62, bulanık yeniden yakalama ~0.40-0.50,
#     düz alan 0.0. (Ölçüldü: tools/_selftest_channels ve gürültü testi.)
#     Bu yüzden eşik erişilebilir aralığın (0..0.65) ortasına, canlı cildi yanlış
#     işaretlememek için üst-orta bandına ayarlandı. DÜŞÜK entropi saldırı
#     lehinedir; sigmoid'e işareti çevrilmiş girer.
ESIK_LBP_ENTROPI = 0.520
KESKINLIK_LBP_ENTROPI = 20.0  # ~0.10 entropi farkı skoru 0.5'ten 0.85'e taşır

# (2) "Düz" kod oranı: tüm komşuları merkeze ±tolerans içinde olan pikseller
#     (kod 0 ve kod 255). AMPİRİK: dokulu içerikte (gürültü/cilt) ~0.30-0.34,
#     bulanık baskı/ekranda 0.45+ seviyesine çıkar. Eşik ikisinin ortası.
ESIK_DUZ_ORAN = 0.400
KESKINLIK_DUZ_ORAN = 14.0

# (3) Renk saçılımı: S ve V standart sapmalarının ortalaması (0..255 ölçeği).
#     Canlı yüzde gölge + dudak/göz + cilt tonu geçişi ~28-55 verir; baskıda
#     mürekkep gamutu ve ekranda panel gamutu bunu ~12-22'ye sıkıştırır.
#     DÜŞÜK saçılım saldırı lehinedir -> işaret çevrilir.
ESIK_RENK_STD = 24.0
KESKINLIK_RENK_STD = 0.22

# (4) Kroma yayılımı: Cb-Cr kovaryans matrisinin izi = var(Cb) + var(Cr).
#     Boulkenafet'in ana bulgusu: kroma kanalları yeniden yakalamada çöker.
#     Canlı ciltte tipik olarak 40+ , baskıda 10-25 bandına iner.
#     DÜŞÜK iz saldırı lehinedir -> işaret çevrilir.
ESIK_CBCR_IZ = 32.0
KESKINLIK_CBCR_IZ = 0.16

# (5) Doygunluk çarpıklığı (skewness). Baskı/ekranda S histogramı sıfıra doğru
#     kırpılır ve ince bir sağ kuyruk bırakır -> güçlü pozitif çarpıklık.
#     Canlı ciltte dağılım daha simetriktir (~0.0-0.8). Ölçek değişmez bir
#     istatistik olduğu için zayıf bir ipucudur; ağırlığı da en düşüktür.
ESIK_DOYGUNLUK_CARPIKLIK = 1.10
KESKINLIK_DOYGUNLUK_CARPIKLIK = 2.0

# --- füzyon ağırlıkları (toplam 1.0) ---------------------------------------
# LBP tabanlı iki öznitelik toplam 0.58 ile baskındır (kanalın adı "doku");
# renk istatistikleri 0.42 ile destekler. Çarpıklık en zayıf kanıt.
AGIRLIKLAR = {
    "entropi": 0.30,
    "duz_oran": 0.28,
    "renk_std": 0.18,
    "cbcr_iz": 0.14,
    "carpiklik": 0.10,
}

# --- güven parametreleri ---------------------------------------------------
GUVEN_YUZ_VAR = 0.92
GUVEN_YUZ_YOK = 0.35  # tam kare üzerinden ölçüm: arka plan dokusu bulaşır
IDEAL_KENAR_PX = 128  # bu boyutun altında LBP mikro-dokusu örneklenemez
MIN_KENAR_PX = 40  # altında ölçüm neredeyse anlamsız
MIN_KONTRAST = 12.0  # gri std; altında (karanlık/aşırı sıkıştırma) güven düşer

# --- ısı haritası ----------------------------------------------------------
ISI_BOYUT = 256  # 16x16 piksellik bloklardan 16x16'lık bir ızgara çıkar
ISI_BLOK_PX = 16


# ---------------------------------------------------------------------------
# LBP altyapısı (skimage yok — tamamen numpy/cv2)
# ---------------------------------------------------------------------------
def _uniform_lut() -> tuple[np.ndarray, tuple[int, int], int]:
    """
    256 kodu 59 kutuya eşleyen tabloyu üretir.

    Uniform pattern: dairesel bit dizisinde 0<->1 geçiş sayısı <= 2.
    P=8 için 58 uniform kod vardır (kod 0 ve 255 -> 0 geçiş; 8*7=56 kod ->
    2 geçiş). Uniform olmayan tüm kodlar tek bir artık kutuda (58) toplanır.
    """
    lut = np.full(256, LBP_P * (LBP_P - 1) + 2, dtype=np.uint8)  # artık kutu = 58
    sonraki = 0
    for kod in range(256):
        bitler = [(kod >> i) & 1 for i in range(LBP_P)]
        gecis = sum(bitler[i] != bitler[(i + 1) % LBP_P] for i in range(LBP_P))
        if gecis <= 2:
            lut[kod] = sonraki
            sonraki += 1
    return lut, (int(lut[0]), int(lut[255])), sonraki + 1


_LBP_LUT, _DUZ_KUTULAR, LBP_KUTU_SAYISI = _uniform_lut()  # LBP_KUTU_SAYISI == 59


def _lbp_kodlari(kanal: np.ndarray, yaricap: int) -> np.ndarray:
    """
    Tolere edilmiş uniform LBP kod haritası (0..58) döndürür.

    Vektörleştirme: her komşu için tek bir cv2.remap (bilineer ara değerleme,
    R=2'deki tam sayı olmayan köşegen konumlar için gerekli) — toplam 8 tur.
    Kenar payı, kopyalanan sınır piksellerinin sahte düz kod üretmemesi için
    sonradan kırpılır.
    """
    kanal = kanal.astype(np.float32)
    h, w = kanal.shape
    xs, ys = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    kod = np.zeros((h, w), dtype=np.uint8)
    for p in range(LBP_P):  # en fazla 8 kaydırma
        aci = 2.0 * np.pi * p / LBP_P
        dx = yaricap * float(np.cos(aci))
        dy = -yaricap * float(np.sin(aci))
        komsu = cv2.remap(
            kanal,
            xs + dx,
            ys + dy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        kod |= ((komsu - kanal) >= LBP_TOLERANS).astype(np.uint8) << p
    kod = kod[yaricap:h - yaricap, yaricap:w - yaricap]
    return _LBP_LUT[kod]


def _lbp_histogram(kanal: np.ndarray, yaricap: int) -> np.ndarray:
    """Normalize (toplamı 1) 59 kutulu uniform LBP histogramı."""
    kutular = _lbp_kodlari(kanal, yaricap)
    hist = np.bincount(kutular.ravel(), minlength=LBP_KUTU_SAYISI).astype(np.float32)
    toplam = float(hist.sum())
    if toplam <= 0.0:
        return hist
    return hist / toplam


def _entropi01(hist: np.ndarray) -> float:
    """Shannon entropisi, log2(59)'a bölünerek 0..1'e normalize edilir."""
    p = hist[hist > 0.0]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)) / np.log2(LBP_KUTU_SAYISI))


# ---------------------------------------------------------------------------
# renk uzayı yardımcıları
# ---------------------------------------------------------------------------
def _renk_kanallari(bgr: np.ndarray) -> dict[str, np.ndarray]:
    """
    Boulkenafet'in önerdiği HSV + YCbCr kanal kümesi (float32).

    Ton (H) OpenCV'de 0..179 aralığındadır ve cilt tonu 0 dikişinin hemen
    yanındadır; sarma nedeniyle sahte doku üretmemesi için 90 derece kaydırılır.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    h = ((hsv[:, :, 0].astype(np.int16) + 90) % 180).astype(np.float32)
    return {
        "H": h,
        "S": hsv[:, :, 1].astype(np.float32),
        "V": hsv[:, :, 2].astype(np.float32),
        "Y": ycrcb[:, :, 0].astype(np.float32),
        "Cr": ycrcb[:, :, 1].astype(np.float32),
        "Cb": ycrcb[:, :, 2].astype(np.float32),
    }


def _carpiklik(x: np.ndarray) -> float:
    """Örnek çarpıklığı (3. standartlaştırılmış moment)."""
    x = x.astype(np.float64).ravel()
    ort = float(x.mean())
    std = float(x.std())
    if std < 1e-6:
        return 0.0
    return float(np.mean(((x - ort) / std) ** 3))


def _yuz_dikdortgen(kare: Frame, pay: float) -> tuple[int, int, int, int]:
    """`Frame.yuz_kirp` ile AYNI geometriyi döndürür (ısı haritası yerleşimi için)."""
    if kare.face_bbox is None:
        return 0, 0, kare.genislik, kare.yukseklik
    x, y, w, h = kare.face_bbox
    dx, dy = int(w * pay), int(h * pay)
    x0 = max(0, x - dx)
    y0 = max(0, y - dy)
    x1 = min(kare.genislik, x + w + dx)
    y1 = min(kare.yukseklik, y + h + dy)
    if x1 <= x0 or y1 <= y0:
        return 0, 0, kare.genislik, kare.yukseklik
    return x0, y0, x1 - x0, y1 - y0


def _isi_haritasi(kirp: np.ndarray, kare: Frame, dikdortgen: tuple[int, int, int, int]) -> np.ndarray:
    """
    Yerel doku kaybı haritası.

    16x16 piksellik bloklarda LBP entropisi hesaplanır; entropi DÜŞÜK olan
    bloklar (doku silinmiş, "plastik" bölgeler) sıcak gösterilir:
    isi = 1 - normalize01(entropi). Çıktı primary kare boyutunda float32 0..1.
    """
    g = cv2.resize(gri(kirp), (ISI_BOYUT, ISI_BOYUT), interpolation=cv2.INTER_AREA)
    kutular = _lbp_kodlari(g.astype(np.float32), 1)  # (ISI_BOYUT-2) kenarlı
    kutular = cv2.resize(
        kutular.astype(np.uint8), (ISI_BOYUT, ISI_BOYUT), interpolation=cv2.INTER_NEAREST
    )
    n = ISI_BOYUT // ISI_BLOK_PX
    # (n, n, 16, 16) biçimine katlayıp blok başına histogram -> entropi
    bloklar = kutular.reshape(n, ISI_BLOK_PX, n, ISI_BLOK_PX).transpose(0, 2, 1, 3)
    bloklar = bloklar.reshape(n * n, ISI_BLOK_PX * ISI_BLOK_PX)
    sayim = np.zeros((n * n, LBP_KUTU_SAYISI), dtype=np.float32)
    np.add.at(sayim, (np.repeat(np.arange(n * n), bloklar.shape[1]), bloklar.ravel()), 1.0)
    sayim /= float(bloklar.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(sayim > 0.0, np.log2(np.maximum(sayim, 1e-12)), 0.0)
    entropi = (-(sayim * log_p).sum(axis=1) / np.log2(LBP_KUTU_SAYISI)).reshape(n, n)

    isi_blok = (1.0 - normalize01(entropi)).astype(np.float32)
    x0, y0, w, h = dikdortgen
    isi_kirp = cv2.resize(isi_blok, (w, h), interpolation=cv2.INTER_LINEAR)
    tam = np.zeros((kare.yukseklik, kare.genislik), dtype=np.float32)
    tam[y0:y0 + h, x0:x0 + w] = np.clip(isi_kirp, 0.0, 1.0)
    return tam


# ---------------------------------------------------------------------------
# kanal
# ---------------------------------------------------------------------------
@kanal_kaydet
class TextureChannel(BaseChannel):
    """Renk-doku (LBP + renk istatistikleri) tabanlı baskı/ekran tespiti."""

    name = "doku"
    requires_video = False
    default_weight = 1.3
    aciklama = (
        "HSV/YCbCr kanallarında uniform LBP histogramları ve renk dağılımı "
        "istatistikleriyle yeniden yakalanmış (baskı/ekran) yüzeyleri ayırır."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        yuz_var = kare.face_bbox is not None
        dikdortgen = _yuz_dikdortgen(kare, YUZ_PAY)
        kirp = kare.yuz_kirp(pay=YUZ_PAY)
        kucuk_kenar = int(min(kirp.shape[0], kirp.shape[1]))

        if kucuk_kenar < 8:
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                attack_hint=SALDIRI_BASKI,
                error=f"yüz bölgesi çok küçük ({kucuk_kenar}px)",
                metrics={"kucuk_kenar_px": float(kucuk_kenar)},
            )

        yuz = cv2.resize(kirp, (ANALIZ_BOYUT, ANALIZ_BOYUT), interpolation=cv2.INTER_AREA)
        kanallar = _renk_kanallari(yuz)

        # --- 1) çok kanallı, çok yarıçaplı LBP histogramları ---------------
        histogramlar = [
            _lbp_histogram(veri, r) for veri in kanallar.values() for r in LBP_YARICAPLAR
        ]
        entropiler = [_entropi01(h) for h in histogramlar]
        lbp_entropi = float(np.mean(entropiler))
        lbp_duz_oran = float(
            np.mean([float(h[_DUZ_KUTULAR[0]] + h[_DUZ_KUTULAR[1]]) for h in histogramlar])
        )

        # --- 2) renk uzayı istatistikleri ----------------------------------
        s_kanal, v_kanal = kanallar["S"], kanallar["V"]
        cb, cr = kanallar["Cb"], kanallar["Cr"]
        renk_std_ort = float((s_kanal.std() + v_kanal.std()) / 2.0)
        cb_cr_yayilim = float(cb.var() + cr.var())  # kovaryans matrisinin izi
        doygunluk_carpiklik = _carpiklik(s_kanal)

        # --- 3) ham ölçümler -> alt skorlar --------------------------------
        # Entropi, renk saçılımı ve kroma yayılımında DÜŞÜK değer saldırı
        # lehinedir; sigmoid artan olduğu için işaretleri (ve eşiği) çeviriyoruz.
        skor_entropi = sigmoid_esik(-lbp_entropi, -ESIK_LBP_ENTROPI, KESKINLIK_LBP_ENTROPI)
        skor_duz = sigmoid_esik(lbp_duz_oran, ESIK_DUZ_ORAN, KESKINLIK_DUZ_ORAN)
        skor_renk_std = sigmoid_esik(-renk_std_ort, -ESIK_RENK_STD, KESKINLIK_RENK_STD)
        skor_cbcr = sigmoid_esik(-cb_cr_yayilim, -ESIK_CBCR_IZ, KESKINLIK_CBCR_IZ)
        skor_carpiklik = sigmoid_esik(
            doygunluk_carpiklik, ESIK_DOYGUNLUK_CARPIKLIK, KESKINLIK_DOYGUNLUK_CARPIKLIK
        )

        skor = (
            AGIRLIKLAR["entropi"] * skor_entropi
            + AGIRLIKLAR["duz_oran"] * skor_duz
            + AGIRLIKLAR["renk_std"] * skor_renk_std
            + AGIRLIKLAR["cbcr_iz"] * skor_cbcr
            + AGIRLIKLAR["carpiklik"] * skor_carpiklik
        )

        # --- 4) güven ------------------------------------------------------
        kontrast = float(gri(yuz).std())
        taban = GUVEN_YUZ_VAR if yuz_var else GUVEN_YUZ_YOK
        f_cozunurluk = float(np.clip(kucuk_kenar / IDEAL_KENAR_PX, 0.25, 1.0))
        if kucuk_kenar < MIN_KENAR_PX:
            f_cozunurluk *= 0.5  # LBP mikro-dokusu bu boyutta örneklenemez
        f_kontrast = float(np.clip(kontrast / MIN_KONTRAST, 0.0, 1.0))
        guven = float(taban * f_cozunurluk * f_kontrast)

        # --- 5) kanıt ------------------------------------------------------
        kanit: list[str] = []
        if skor_entropi >= 0.5:
            kanit.append(
                f"LBP histogram entropisi {lbp_entropi:.3f} (eşik {ESIK_LBP_ENTROPI:.2f}); "
                f"cilt mikro-dokusu silinmiş, düz kod oranı %{lbp_duz_oran * 100:.1f}."
            )
        else:
            kanit.append(
                f"LBP entropisi {lbp_entropi:.3f} yüksek, düz kod oranı %{lbp_duz_oran * 100:.1f}; "
                "mikro-doku canlı cilt ile uyumlu."
            )
        if skor_renk_std >= 0.5 or skor_cbcr >= 0.5:
            kanit.append(
                f"Renk dağılımı dar: S/V std {renk_std_ort:.1f} (eşik {ESIK_RENK_STD:.0f}), "
                f"Cb-Cr kovaryans izi {cb_cr_yayilim:.1f} (eşik {ESIK_CBCR_IZ:.0f})."
            )
        else:
            kanit.append(
                f"Renk saçılımı normal: S/V std {renk_std_ort:.1f}, "
                f"Cb-Cr izi {cb_cr_yayilim:.1f}."
            )
        if skor_carpiklik >= 0.6:
            kanit.append(
                f"Doygunluk histogramı sıfıra kırpılmış (çarpıklık {doygunluk_carpiklik:.2f}) "
                "— baskı gamut daralmasına işaret."
            )
        if not yuz_var:
            kanit.append("Yüz kutusu bulunamadı; ölçüm tam kare üzerinde, güven düşürüldü.")

        return ChannelResult(
            name=self.name,
            attack_score=skor,
            confidence=guven,
            evidence=kanit[:3],
            metrics={
                "lbp_entropi": lbp_entropi,
                "lbp_duz_oran": lbp_duz_oran,
                "renk_std_ort": renk_std_ort,
                "cb_cr_yayilim": cb_cr_yayilim,
                "doygunluk_carpiklik": doygunluk_carpiklik,
                "skor_entropi": skor_entropi,
                "skor_duz_oran": skor_duz,
                "skor_renk_std": skor_renk_std,
                "skor_cbcr_iz": skor_cbcr,
                "skor_carpiklik": skor_carpiklik,
                "entropi_std": float(np.std(entropiler)),
                "kontrast": kontrast,
                "kucuk_kenar_px": float(kucuk_kenar),
                "yuz_bulundu": float(yuz_var),
            },
            heatmap=_isi_haritasi(kirp, kare, dikdortgen),
            attack_hint=SALDIRI_BASKI,
        )
