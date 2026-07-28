"""
DCT / JPEG analiz kanalı — bölgesel sıkıştırma tutarsızlığı.

Matematik
---------
JPEG, görüntüyü 8x8 bloklara ayırır ve her blok için 2B DCT-II alır:

    C(u,v) = a(u) a(v) SUM_x SUM_y I(x,y)
             cos((2x+1) u pi / 16) cos((2y+1) v pi / 16)

Ortonormal biçimde bu, D matrisiyle  C = D B D^T  çarpımıdır; burada
D[u,x] = a(u) cos((2x+1) u pi / 16), a(0)=sqrt(1/8), a(u>0)=sqrt(2/8).
Tüm blokları tek einsum ile aynı anda dönüştürüyoruz (hız: 512x512 ~100 ms).

Kodlayıcı her katsayıyı kendi kuantalama adımına böler ve yuvarlar:
C_q = round(C / q). Çözülen görüntünün DCT katsayıları bu yüzden artık
sürekli değildir; **q adımlı bir kafes** üzerinde yoğunlaşır. Kanalın çekirdek
ölçümü bu kafesin gücüdür ve şu dairesel istatistikle ölçülür:

    R(q) = | ortalama_n exp( 2*pi*i * C_n / q ) |

C değerleri q'nun katlarına oturuyorsa faz her örnekte ~0'dır ve R(q) -> 1
olur; sürekli (kafessiz) bir dağılımda R(q) küçüktür. R(q) katsayı ölçeğiyle
de büyüdüğü için ham R yanıltıcıdır: yerel medyan trendini (q ekseninde +-5
komşu) çıkarıp **taban-düzeltilmiş kafes gücü** kullanırız. Bu, dokudan ve
katsayı genliğinden bağımsız, saf "kuantalanmış mı?" ölçüsüdür.

Neden saldırıyı ele verir
-------------------------
Bir yüz bölgesi yapıştırıldığında, GenAI ile yeniden üretildiğinde ya da
kadrajın bir parçası ayrı bir kalitede yeniden kodlandığında, o bölgenin
kuantalama adımı kadrajın geri kalanından FARKLI olur. Tek seferde
sıkıştırılmış doğal bir fotoğrafta tüm hücrelerin tahmini q'su aynıdır
(ölçtük: hücreler arası değişim katsayısı 0.00-0.13); bir bölge yeniden
sıkıştırılmışsa 0.43-0.73'e fırlar. Kanalın ana ölçümü budur.

Kartın uyarısı koda gömülüdür: **yüksek sıkıştırma tek başına saldırı
değildir.** WhatsApp/sosyal medya görüntüsü de ağır sıkıştırılmıştır. Bu
yüzden "sıkıştırma şiddeti" terimleri (double_jpeg, sifir_kuantize) bölgesel
tutarlılık ölçülebildiğinde ve TUTARLI çıktığında bir frenle (bkz.
TUTARLILIK_FREN_TABAN) küçültülür; skoru yukarı çeken şey TUTARSIZLIKTIR.

`sikistirma` kanalından farkı
-----------------------------
`sikistirma` uzamsal alanda çalışır: ELA (yeniden kodlama hatası), 8x8 blok
SINIRI süreksizliği ve medyan artığı istatistiği. Bu kanal ise frekans
alanında, katsayıların KENDİ dağılımına bakar: bant enerjileri, sıfıra
kuantize oranı, kuantalama kafesinin gücü/adımı ve bu adımın kadraj boyunca
ne kadar değiştiği. Ortak hiçbir ölçüm yeniden hesaplanmaz; blok sınırı
enerjisi burada hiç kullanılmaz.

Dürüstlük notu
--------------
Kuantalama tablosu elimizde olmadan "tek mi çift mi sıkıştırma" ayrımı
güvenilir biçimde yapılamaz: q90->q40 gibi ikinci adımın çok daha kaba olduğu
durumda ilk kafes tamamen silinir. Bu yüzden `double_jpeg_skoru`, dürüst
adıyla, **kuantalama kafesi kanıtıdır**: bir yeniden kodlamanın bıraktığı iz.
Tek başına suçlayıcı değildir, füzyonda ancak tutarsızlıkla birlikte ağırlık
kazanır. Kaynak PNG/BMP ise güven bilinçli olarak 0.45'e çekilir.
"""

from __future__ import annotations

import os
import warnings
from functools import lru_cache

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, normalize01, sigmoid_esik
from ..types import SALDIRI_DEEPFAKE, AnalysisContext, ChannelResult

# --- DCT / bant tanımları --------------------------------------------------
BLOK = 8  # JPEG DCT blok kenarı
DUSUK_BANT = (1, 6)  # zigzag sırası 1..5  (DC=0 hariç)
ORTA_BANT = (6, 21)  # zigzag sırası 6..20
YUKSEK_BANT = (21, 64)  # zigzag sırası 21..63
SONDA_BANT = (1, 10)  # kafes/çift-sıkıştırma sondası: zigzag 1..9 (en dolu AC'ler)

# |C| bu eşiğin altındaysa katsayı pratikte sıfıra kuantize olmuştur.
# 8 bit piksel + ortonormal DCT'de yuvarlama gürültüsü ~0.3'tür, 0.5 güvenli.
SIFIR_ESIK = 0.5

# --- kuantalama kafesi -----------------------------------------------------
# Aranan kuantalama adımları. JPEG'de AC adımları q95'te 1-2, q90'da ~3,
# q75'te ~7, q40'ta ~16, q25'te ~24'tür; 32 tavanı bu bandı fazlasıyla kapsar.
KAFES_Q_MIN, KAFES_Q_MAX = 2, 32
KAFES_TREND_YARICAP = 5  # yerel medyan taban için q ekseninde komşuluk
# Kafes gücünün ölçülen erişilebilir aralığı (taban düzeltmesinden sonra):
#   JPEG izi YOK  : PNG doğal 0.031, saf gürültü 0.019, düz alan 0.000,
#                   aşırı yumuşatma 0.013, 4x upsample 0.025, q98 0.032, q95 0.095
#   JPEG izi VAR  : q90 0.716, q80 0.786, q75 0.743, q60 0.551, q40 0.447,
#                   q25 0.398, q15 0.297
# 0.20: iki kümenin arasındaki geniş boşluğun ortası — kafes "var" kabul eşiği.
KAFES_VAR_ESIK = 0.20
# Bir katsayı sütununun kafes tahmini için gereken en az yayılım. Düz alanda
# katsayılar ~0'dır ve her q için R=1 çıkar; bu sahte kilidi engeller.
MIN_KATSAYI_STD = 0.8
# Kafes tahmini için kullanılacak en fazla blok (hız tavanı; 1080p'de bile <150 ms).
GLOBAL_ORNEK_TAVANI = 12000
HUCRE_ORNEK_TAVANI = 1500
MIN_KAFES_ORNEK = 200  # bunun altında kafes istatistiği gürültüdür

# Kafes tepelerinin ZARFINDAKİ ikincil periyodiklik (çift kuantalamanın klasik
# "periyodik boşluk" izi). Ölçülen aralık: kafessiz görüntülerde 0.000-0.024,
# tek/çift JPEG'de 0.03-0.24. 0.25 referansı ölçülen tavana denk gelir.
ZARF_REF = 0.25
ZARF_MIN_TEPE = 6  # zarf FFT'si için gereken en az kafes noktası

# double_jpeg_skoru = bu ağırlıklarla kafes gücü + zarf periyodikliği
AGIRLIK_KAFES_ICINDE = 0.65
AGIRLIK_ZARF_ICINDE = 0.35

# --- eşikler (hepsi yukarıdaki ampirik ölçümlerden) ------------------------
# double_jpeg_skoru ölçülen aralık: PNG 0.020, q95 0.095 | q90 0.775,
# q40 0.533, double q90->q40 0.548, s002_dusuk_kalite 0.513.
DOUBLE_ESIK = 0.35
DOUBLE_KESKINLIK = 7.0

# sifir_kuantize_oran ölçülen aralık: saf gürültü 0.008, PNG doğal 0.056,
# q95 0.268, q90 0.432, q75 0.628, q60 0.716, q40 0.815, q25 0.881, düz alan 1.0.
# 0.72 ~ q60 seviyesi: bunun altı sıradan sıkıştırma, üstü agresif kuantalama.
SIFIR_ORAN_ESIK = 0.72
SIFIR_ORAN_KESKINLIK = 7.0

# Yüksek bant kaybı = -log10(yuksek/dusuk enerji oranı).
# Ölçülen: saf gürültü 0.00, doğal fotoğraf 0.93, q40 1.10, q25 1.48, q15 2.10,
# ekran replay 2.39, poster baskı 3.55, aşırı yumuşatma 3.77, 4x upsample 3.29.
# 2.00 eşiği doğal fotoğraf ile yeniden-yakalama/aşırı yumuşatma arasında durur.
BANT_KAYBI_ESIK = 2.00
BANT_KAYBI_KESKINLIK = 2.0

# bolgesel_tutarsizlik = hücreler arası kuantalama adımının değişim katsayısı.
# Ölçülen: tek seferde sıkıştırılmış q90/q80/q75 0.000, q60 0.091, q40 0.126,
# q25 0.058 | bir bölgesi yeniden sıkıştırılmış: q75 yaması 0.433, q60 0.638,
# q40 0.727, q25 0.720. 0.30 eşiği bu iki kümenin tam ortasıdır.
BOLGESEL_ESIK = 0.30
BOLGESEL_KESKINLIK = 10.0

# Yüz/arka plan kuantalama adımı sapması: max(oran, 1/oran) >= 1.
# Aynı kaynaktan gelen tek sıkıştırmada 1.00'dir (aynı q). 1.35 = adımın
# bölgeler arasında en az üçte bir oynaması.
YUZ_ARKAPLAN_Q_ESIK = 1.35
YUZ_ARKAPLAN_KESKINLIK = 6.0

# --- füzyon ağırlıkları (kart: bölgesel tutarsızlık en yüksek) -------------
AGIRLIK_BOLGESEL = 0.45
AGIRLIK_DOUBLE = 0.25
AGIRLIK_SIFIR = 0.15
AGIRLIK_BANT = 0.15

# Kartın uyarısının kodu: sıkıştırma TUTARLI ise şiddet terimlerini kıs.
# Bölgesel skor 0 iken çarpan bu taban, 1 iken 1.0 olur.
TUTARLILIK_FREN_TABAN = 0.35
# Bölgesel ölçüm hiç yapılamadıysa (kafes yok) ne tutarlı ne tutarsız
# diyebiliriz; ortada bir çarpan kullanılır.
TUTARLILIK_FREN_OLCULEMEZ = 0.60

# --- güven -----------------------------------------------------------------
GUVEN_TABAN = 0.85
KAYIPSIZ_UZANTILAR = {".png", ".bmp", ".tif", ".tiff"}
GUVEN_KAYIPSIZ_TAVAN = 0.45  # kayıpsız kapsayıcıda JPEG izi zaten yok/anlamsız
GUVEN_VIDEO_CARPANI = 0.75  # video kodeği de kendi 8x8 kafesini bırakır
MIN_KENAR = 256
COK_KUCUK_KENAR = 128
# Kadrajda hiç AC enerjisi yoksa (düz alan) ölçülecek bir şey yoktur.
MIN_AC_ENERJI = 0.05

# --- hücre ızgarası --------------------------------------------------------
HUCRE_MIN_BLOK, HUCRE_MAX_BLOK = 4, 16  # hücre kenarı (blok cinsinden)
HEDEF_HUCRE_SAYISI = 4  # her eksende yaklaşık bu kadar hücre
MIN_GECERLI_HUCRE = 4  # değişim katsayısı için gereken en az geçerli hücre
HARITA_REF_SAPMA = 0.60  # ısı haritasında %60 bağıl q sapması = tam kırmızı


@lru_cache(maxsize=1)
def _dct_matrisi() -> np.ndarray:
    """Ortonormal 8x8 DCT-II matrisi D; C = D @ B @ D.T."""
    x = np.arange(BLOK, dtype=np.float64)
    u = np.arange(BLOK, dtype=np.float64).reshape(-1, 1)
    D = np.cos((2.0 * x + 1.0) * u * np.pi / (2.0 * BLOK)) * np.sqrt(2.0 / BLOK)
    D[0] *= np.sqrt(0.5)
    return D.astype(np.float32)


@lru_cache(maxsize=1)
def _zigzag() -> np.ndarray:
    """8x8 zigzag tarama sırasının düz (0..63) indeksleri."""
    sira: list[tuple[int, int]] = []
    for kosegen in range(2 * BLOK - 1):
        cift = [(i, kosegen - i) for i in range(kosegen + 1) if i < BLOK and kosegen - i < BLOK]
        if kosegen % 2 == 0:
            cift = cift[::-1]
        sira.extend(cift)
    return np.array([r * BLOK + c for r, c in sira], dtype=np.int32)


def _blok_dct(g: np.ndarray) -> tuple[np.ndarray, int, int]:
    """
    Griyi 8x8 bloklara böler (kenar artığı kırpılır) ve hepsinin 2B DCT'sini
    tek einsum ile alır. Dönüş: (bh, bw, 64) katsayı yığını.
    """
    h, w = g.shape[:2]
    bh, bw = h // BLOK, w // BLOK
    kirpik = g[: bh * BLOK, : bw * BLOK].astype(np.float32)
    bloklar = kirpik.reshape(bh, BLOK, bw, BLOK).transpose(0, 2, 1, 3)
    D = _dct_matrisi()
    katsayi = np.einsum("ux,ijxy,vy->ijuv", D, bloklar, D, optimize=True)
    return katsayi.reshape(bh, bw, BLOK * BLOK), bh, bw


def _ornekle(a: np.ndarray, tavan: int) -> np.ndarray:
    """(n, k) örnek yığınını sabit adımla `tavan` satıra indirir (hız)."""
    n = a.shape[0]
    if n <= tavan:
        return a
    return a[:: int(np.ceil(n / tavan))]


def _kafes_gucu(katsayi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Taban-düzeltilmiş kuantalama kafesi gücü.

    `katsayi`: (..., n, k) — son iki eksen örnek ve sonda katsayısı.
    Her k için R(q) = |mean_n exp(2*pi*i*C/q)| hesaplanır, q ekseninde yerel
    medyan trend çıkarılır ve en büyük artık "kafes gücü", onun q'su
    "kuantalama adımı" olarak döner. Yayılımı yetersiz sütunlar NaN olur.

    Dönüş: (adim, guc) — her ikisi de (..., k) biçiminde.
    """
    qler = np.arange(KAFES_Q_MIN, KAFES_Q_MAX + 1, dtype=np.float32)
    R = np.empty((qler.size,) + katsayi.shape[:-2] + katsayi.shape[-1:], dtype=np.float32)
    for i, q in enumerate(qler):
        faz = katsayi * np.float32(2.0 * np.pi / float(q))
        R[i] = np.hypot(np.cos(faz).mean(axis=-2), np.sin(faz).mean(axis=-2))

    # Yerel medyan taban: R(q) katsayı ölçeğiyle düzgün biçimde artar, kafes
    # ise TEK bir q'da (ve bölenlerinde) keskin sıçrama yapar.
    taban = np.empty_like(R)
    nq = qler.size
    for i in range(nq):
        a, b = max(0, i - KAFES_TREND_YARICAP), min(nq, i + KAFES_TREND_YARICAP + 1)
        pencere = np.delete(R[a:b], i - a, axis=0)
        taban[i] = np.median(pencere, axis=0)
    fazla = R - taban

    en_iyi = np.argmax(fazla, axis=0)
    guc = np.take_along_axis(fazla, en_iyi[None], axis=0)[0]
    adim = qler[en_iyi]

    yeterli = katsayi.std(axis=-2) >= MIN_KATSAYI_STD
    guc = np.where(yeterli, guc, np.nan).astype(np.float32)
    adim = np.where(yeterli, adim, np.nan).astype(np.float32)
    return adim, guc


def _zarf_periyodikligi(degerler: np.ndarray, adim: float) -> float:
    """
    Kafes tepelerinin zarfındaki ikincil periyodiklik.

    Katsayılar `adim` kafesine yuvarlanıp her kafes noktasının doluluğu
    sayılır; bu zarfın FFT'sinde DC ve genel eğim (k=1) dışındaki en güçlü
    bileşenin oransal gücü ölçülür. Çift kuantalamanın bıraktığı periyodik
    boşluk/tepe deseni burada görünür.
    """
    if not np.isfinite(adim) or adim < KAFES_Q_MIN:
        return 0.0
    kmax = int(60.0 / float(adim))
    if kmax < ZARF_MIN_TEPE:
        return 0.0
    k = np.round(degerler / float(adim)).astype(np.int32)
    k = k[np.abs(k) <= kmax]
    if k.size < MIN_KAFES_ORNEK:
        return 0.0
    zarf = np.bincount(k + kmax, minlength=2 * kmax + 1).astype(np.float64)
    toplam = zarf.sum()
    if toplam <= 0:
        return 0.0
    zarf /= toplam
    guc = np.abs(np.fft.rfft(zarf - zarf.mean())) ** 2
    if guc.size < 4:
        return 0.0
    return float(guc[2:].max() / (guc[1:].sum() + 1e-15))


def _bant_olcumleri(d: np.ndarray, zz: np.ndarray) -> tuple[float, float, float, float]:
    """(dusuk_enerji, orta_enerji, yuksek_enerji, sifir_kuantize_oran)."""
    dusuk = float(np.mean(d[:, zz[DUSUK_BANT[0]:DUSUK_BANT[1]]] ** 2))
    orta = float(np.mean(d[:, zz[ORTA_BANT[0]:ORTA_BANT[1]]] ** 2))
    yuksek = float(np.mean(d[:, zz[YUKSEK_BANT[0]:YUKSEK_BANT[1]]] ** 2))
    sifir = float(np.mean(np.abs(d[:, zz[1:]]) < SIFIR_ESIK))
    return dusuk, orta, yuksek, sifir


def _degisim_katsayisi(a: np.ndarray) -> float:
    """std/ortalama; geçerli hücre sayısı yetersizse NaN."""
    gecerli = a[np.isfinite(a)]
    if gecerli.size < MIN_GECERLI_HUCRE:
        return float("nan")
    return float(gecerli.std() / (abs(float(gecerli.mean())) + 1e-9))


@kanal_kaydet
class DctJpegChannel(BaseChannel):
    """8x8 DCT bant istatistikleri ve bölgesel kuantalama tutarsızlığı."""

    name = "dct_jpeg"
    requires_video = False
    default_weight = 1.0
    aciklama = (
        "8x8 DCT katsayı bantları, sıfıra kuantize oranı ve kuantalama kafesi "
        "gücüyle kadrajın farklı bölgelerindeki sıkıştırma tutarsızlığını arar."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        bgr = kare.bgr
        g = gri(bgr) if bgr.ndim == 3 else bgr
        H, W = g.shape[:2]
        olcumler: dict[str, float] = {"genislik": float(W), "yukseklik": float(H)}

        C, bh, bw = _blok_dct(g)
        olcumler["blok_sayisi"] = float(bh * bw)
        if bh < 2 or bw < 2:
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                attack_hint=SALDIRI_DEEPFAKE,
                error=f"görüntü 8x8 DCT için çok küçük ({W}x{H})",
                metrics=olcumler,
            )

        zz = _zigzag()
        duz = C.reshape(-1, BLOK * BLOK)
        sonda_idx = zz[SONDA_BANT[0]:SONDA_BANT[1]]

        # --- 1) bant enerjileri ve sıfıra kuantize oranı ---------------------
        e_dusuk, e_orta, e_yuksek, sifir_oran = _bant_olcumleri(duz, zz)
        yuksek_dusuk = e_yuksek / (e_dusuk + 1e-6)
        orta_dusuk = e_orta / (e_dusuk + 1e-6)
        # Yüksek bandın çöküşü logaritmik ölçekte daha okunaklıdır.
        bant_kaybi = float(-np.log10(max(yuksek_dusuk, 1e-6)))

        # --- 2) global kuantalama kafesi -------------------------------------
        global_ornek = _ornekle(duz[:, sonda_idx], GLOBAL_ORNEK_TAVANI)
        if global_ornek.shape[0] >= MIN_KAFES_ORNEK:
            adimlar, gucler = _kafes_gucu(global_ornek)
        else:
            adimlar = gucler = np.full(sonda_idx.size, np.nan, dtype=np.float32)
        kafes_var = bool(np.any(np.isfinite(gucler)))
        kafes_guc = float(np.nanmean(gucler)) if kafes_var else 0.0
        kafes_adim = float(np.nanmedian(adimlar)) if kafes_var else 0.0

        # --- 3) çift sıkıştırma: kafes tepelerinin zarf periyodikliği --------
        zarflar = [
            _zarf_periyodikligi(global_ornek[:, i], float(adimlar[i]))
            for i in range(sonda_idx.size)
        ]
        zarf_periyot = float(np.mean(zarflar)) if zarflar else 0.0
        double_jpeg_skoru = float(
            AGIRLIK_KAFES_ICINDE * np.clip(kafes_guc, 0.0, 1.0)
            + AGIRLIK_ZARF_ICINDE * np.clip(zarf_periyot / ZARF_REF, 0.0, 1.0)
        )

        # --- 4) bölgesel tutarsızlık (kartın ana fikri) ----------------------
        hucre_blok = int(np.clip(min(bh, bw) // HEDEF_HUCRE_SAYISI, HUCRE_MIN_BLOK, HUCRE_MAX_BLOK))
        nch, ncw = bh // hucre_blok, bw // hucre_blok
        q_harita = np.full((max(nch, 1), max(ncw, 1)), np.nan, dtype=np.float32)
        z_harita = np.zeros_like(q_harita)
        o_harita = np.zeros_like(q_harita)
        bolgesel_olculdu = False
        bolgesel_cv = float("nan")
        gecerli_hucre = 0

        if nch >= 2 and ncw >= 2:
            # Hücreleri tek yığında topla: (nch*ncw, blok, 9) -> tek seferde kafes.
            kesilmis = C[: nch * hucre_blok, : ncw * hucre_blok]
            hucreler = kesilmis.reshape(nch, hucre_blok, ncw, hucre_blok, BLOK * BLOK)
            hucreler = hucreler.transpose(0, 2, 1, 3, 4).reshape(nch * ncw, hucre_blok * hucre_blok, -1)
            for h_i in range(nch * ncw):
                blok = hucreler[h_i]
                hd, _, hy, hz = _bant_olcumleri(blok, zz)
                z_harita.flat[h_i] = hz
                o_harita.flat[h_i] = hy / (hd + 1e-6)
            sonda_h = _ornekle_hucre(hucreler[:, :, sonda_idx], HUCRE_ORNEK_TAVANI)
            if sonda_h.shape[1] >= MIN_KAFES_ORNEK:
                h_adim, h_guc = _kafes_gucu(sonda_h)  # (nhucre, 9)
                # Yalnızca kafesi gerçekten çözülen hücreler sayılır.
                guvenilir = np.isfinite(h_guc) & (h_guc >= KAFES_VAR_ESIK)
                sayim = guvenilir.sum(axis=1)
                # Kafesi çözülemeyen hücrelerde satırın tamamı NaN olur; nanmedian
                # bunu RuntimeWarning ile bildirir. Beklenen durum olduğu için
                # uyarı bastırılır (sonuç zaten np.nan olarak işaretleniyor).
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    hucre_q = np.where(
                        sayim >= 3,
                        np.nanmedian(np.where(guvenilir, h_adim, np.nan), axis=1),
                        np.nan,
                    )
                q_harita = hucre_q.reshape(nch, ncw).astype(np.float32)
                gecerli_hucre = int(np.isfinite(q_harita).sum())
                bolgesel_cv = _degisim_katsayisi(q_harita)
                bolgesel_olculdu = bool(np.isfinite(bolgesel_cv))

        bolgesel_tutarsizlik = float(bolgesel_cv) if bolgesel_olculdu else 0.0

        # --- 5) yüz / arka plan karşılaştırması ------------------------------
        yuz_var = kare.face_bbox is not None
        yuz_arkaplan_orani = 1.0
        yuz_arkaplan_q_sapma = 1.0
        yuz_q = arkaplan_q = float("nan")
        maske = self._yuz_blok_maskesi(kare, bh, bw)
        if maske is not None and 4 <= int(maske.sum()) <= maske.size - 4:
            ic = C[maske]
            dis = C[~maske]
            i_d, _, i_y, _ = _bant_olcumleri(ic, zz)
            d_d, _, d_y, _ = _bant_olcumleri(dis, zz)
            yuz_arkaplan_orani = float(
                ((i_y / (i_d + 1e-6)) + 1e-6) / ((d_y / (d_d + 1e-6)) + 1e-6)
            )
            if kafes_var:
                yuz_q = self._bolge_q(ic[:, sonda_idx])
                arkaplan_q = self._bolge_q(dis[:, sonda_idx])
                if np.isfinite(yuz_q) and np.isfinite(arkaplan_q) and arkaplan_q > 0:
                    oran = float(yuz_q / arkaplan_q)
                    yuz_arkaplan_q_sapma = float(max(oran, 1.0 / max(oran, 1e-6)))

        # --- 6) skorlama ------------------------------------------------------
        skor_bolgesel_cv = (
            sigmoid_esik(bolgesel_tutarsizlik, BOLGESEL_ESIK, BOLGESEL_KESKINLIK)
            if bolgesel_olculdu
            else 0.0
        )
        skor_yuz_q = sigmoid_esik(yuz_arkaplan_q_sapma, YUZ_ARKAPLAN_Q_ESIK, YUZ_ARKAPLAN_KESKINLIK)
        # Bölgesel terim: hücre ızgarası ile yüz/arka plan karşılaştırmasının
        # daha güçlü olanı — yama küçükse ızgara, yüz yeniden üretilmişse ikincisi yakalar.
        skor_bolgesel = float(max(skor_bolgesel_cv, skor_yuz_q if np.isfinite(yuz_q) else 0.0))
        skor_double = sigmoid_esik(double_jpeg_skoru, DOUBLE_ESIK, DOUBLE_KESKINLIK)
        skor_sifir = sigmoid_esik(sifir_oran, SIFIR_ORAN_ESIK, SIFIR_ORAN_KESKINLIK)
        skor_bant = sigmoid_esik(bant_kaybi, BANT_KAYBI_ESIK, BANT_KAYBI_KESKINLIK)

        # Kartın uyarısı: sıkıştırma şiddeti TEK BAŞINA saldırı değil.
        # Tutarlı sıkıştırma ölçüldüyse şiddet terimlerini fren ile kıs.
        if bolgesel_olculdu:
            fren = TUTARLILIK_FREN_TABAN + (1.0 - TUTARLILIK_FREN_TABAN) * skor_bolgesel
        else:
            fren = TUTARLILIK_FREN_OLCULEMEZ

        agirliklar = [AGIRLIK_BOLGESEL, AGIRLIK_DOUBLE, AGIRLIK_SIFIR, AGIRLIK_BANT]
        skorlar = [skor_bolgesel, skor_double * fren, skor_sifir * fren, skor_bant]
        if not bolgesel_olculdu and not np.isfinite(yuz_q):
            agirliklar[0] = 0.0  # ölçemediğimiz terimi uydurmayız
        toplam = float(sum(agirliklar))
        attack_score = (
            float(sum(a * s for a, s in zip(agirliklar, skorlar)) / toplam) if toplam > 1e-6 else 0.0
        )

        # --- 7) ısı haritası ---------------------------------------------------
        heatmap = self._isi_haritasi(q_harita, z_harita, H, W, nch, ncw, hucre_blok, gecerli_hucre)

        # --- 8) güven ----------------------------------------------------------
        uzanti = os.path.splitext(ctx.kaynak)[1].lower()
        guven = GUVEN_TABAN
        kanit: list[str] = []
        ac_enerji = float(e_dusuk + e_orta + e_yuksek)
        if ac_enerji < MIN_AC_ENERJI:
            guven = 0.0
            kanit.append(f"Kadrajda AC enerjisi yok ({ac_enerji:.3f}); DCT istatistiği anlamsız.")
        # Kap formatı tek başına belirleyici DEĞİLDİR: JPEG olarak sıkıştırılıp
        # sonra PNG'ye kaydedilmiş bir görüntüde kuantalama izi PİKSELLERDE durur
        # ve okunabilir. Bu yüzden kayıpsız kap cezası yalnızca kafes de zayıfsa
        # uygulanır; güçlü kafes varsa kanıt gerçektir ve güven kısılmaz.
        if uzanti in KAYIPSIZ_UZANTILAR and (not kafes_var or kafes_guc < KAFES_VAR_ESIK):
            guven = min(guven, GUVEN_KAYIPSIZ_TAVAN)
        if ctx.video_mu or str(ctx.meta.get("tur", "")) == "video":
            guven *= GUVEN_VIDEO_CARPANI
        kisa_kenar = min(H, W)
        if kisa_kenar < COK_KUCUK_KENAR:
            guven *= 0.35
        elif kisa_kenar < MIN_KENAR:
            guven *= 0.65
        if not kafes_var or kafes_guc < KAFES_VAR_ESIK:
            guven *= 0.55  # kuantalama kafesi yok: kanalın ana sinyali ölçülemiyor
        if not bolgesel_olculdu:
            guven *= 0.70
        if not yuz_var:
            guven *= 0.90  # yüz/arka plan karşılaştırması kare merkezine düştü
        guven = float(np.clip(guven, 0.0, 1.0))

        # --- 9) kanıt ----------------------------------------------------------
        if kafes_guc >= KAFES_VAR_ESIK:
            kanit.append(
                f"Kuantalama kafesi bulundu: adım q={kafes_adim:.0f}, kafes gücü "
                f"{kafes_guc:.2f}, çift sıkıştırma göstergesi {double_jpeg_skoru:.2f}."
            )
        else:
            kanit.append(
                f"Belirgin bir JPEG kuantalama kafesi yok (kafes gücü {kafes_guc:.2f} "
                f"< {KAFES_VAR_ESIK:.2f}); sıkıştırma geçmişi okunamıyor."
            )
        if bolgesel_olculdu:
            kanit.append(
                f"Bölgesel tutarsızlık {bolgesel_tutarsizlik:.2f} "
                f"({gecerli_hucre}/{nch * ncw} hücrede kafes çözüldü); "
                + (
                    "kadrajın farklı bölgeleri farklı kalitede sıkıştırılmış."
                    if skor_bolgesel_cv >= 0.5
                    else "sıkıştırma kadraj boyunca tutarlı."
                )
            )
        if np.isfinite(yuz_q) and yuz_arkaplan_q_sapma >= YUZ_ARKAPLAN_Q_ESIK:
            kanit.append(
                f"Yüz bölgesi q={yuz_q:.0f}, arka plan q={arkaplan_q:.0f} "
                f"(sapma {yuz_arkaplan_q_sapma:.2f}): yüz farklı sıkıştırma geçmişi taşıyor."
            )
        elif bant_kaybi >= BANT_KAYBI_ESIK:
            kanit.append(
                f"Yüksek/düşük DCT bant oranı {yuksek_dusuk:.5f} (kayıp {bant_kaybi:.2f} dek), "
                f"AC katsayılarının %{100.0 * sifir_oran:.0f}'i sıfıra kuantize — aşırı sıkıştırma "
                f"veya yeniden yakalama izi."
            )
        if uzanti in KAYIPSIZ_UZANTILAR:
            kanit.append(
                f"Kaynak kayıpsız ({uzanti}): JPEG izi kapsayıcıdan değil içerikten gelir, "
                f"güven {GUVEN_KAYIPSIZ_TAVAN:.2f} ile sınırlandı."
            )
        kanit = kanit[:3]

        olcumler.update(
            {
                "dct_dusuk_enerji": e_dusuk,
                "dct_orta_enerji": e_orta,
                "dct_yuksek_enerji": e_yuksek,
                "dct_yuksek_dusuk_orani": float(yuksek_dusuk),
                "dct_orta_dusuk_orani": float(orta_dusuk),
                "yuksek_bant_kaybi": bant_kaybi,
                "sifir_kuantize_oran": sifir_oran,
                "kafes_gucu": kafes_guc,
                "kafes_adimi": kafes_adim,
                "kafes_zarf_periyodikligi": zarf_periyot,
                "double_jpeg_skoru": double_jpeg_skoru,
                "bolgesel_tutarsizlik": bolgesel_tutarsizlik,
                "bolgesel_olculdu": float(bolgesel_olculdu),
                "hucre_sayisi": float(nch * ncw),
                "gecerli_hucre": float(gecerli_hucre),
                "hucre_kenari_blok": float(hucre_blok),
                "hucre_sifir_oran_cv": float(_degisim_katsayisi(z_harita)),
                "hucre_bant_orani_cv": float(_degisim_katsayisi(o_harita)),
                "yuz_arkaplan_dct_orani": float(yuz_arkaplan_orani),
                "yuz_arkaplan_q_sapma": float(yuz_arkaplan_q_sapma),
                "yuz_q": float(yuz_q),
                "arkaplan_q": float(arkaplan_q),
                "tutarlilik_freni": float(fren),
                "skor_bolgesel": float(skor_bolgesel),
                "skor_double": float(skor_double),
                "skor_sifir": float(skor_sifir),
                "skor_bant": float(skor_bant),
                "yuz_bulundu": float(yuz_var),
            }
        )

        return ChannelResult(
            name=self.name,
            attack_score=attack_score,
            confidence=guven,
            evidence=kanit,
            metrics=olcumler,
            heatmap=heatmap,
            attack_hint=SALDIRI_DEEPFAKE,
        )

    # --- yardımcılar --------------------------------------------------------
    @staticmethod
    def _yuz_blok_maskesi(kare, bh: int, bw: int) -> np.ndarray | None:
        """Yüz kutusunu (yoksa kare merkezinin %50'sini) blok ızgarasına maskeler."""
        if kare.face_bbox is not None:
            x, y, w, h = kare.face_bbox
        else:
            w, h = kare.genislik // 2, kare.yukseklik // 2
            x, y = kare.genislik // 4, kare.yukseklik // 4
        x0 = int(np.clip(x // BLOK, 0, bw))
        y0 = int(np.clip(y // BLOK, 0, bh))
        x1 = int(np.clip(-(-(x + w) // BLOK), 0, bw))
        y1 = int(np.clip(-(-(y + h) // BLOK), 0, bh))
        if x1 <= x0 or y1 <= y0:
            return None
        maske = np.zeros((bh, bw), dtype=bool)
        maske[y0:y1, x0:x1] = True
        return maske

    @staticmethod
    def _bolge_q(sonda: np.ndarray) -> float:
        """Bir bölgenin (blok listesi) kuantalama adımı tahmini."""
        ornek = _ornekle(sonda, GLOBAL_ORNEK_TAVANI)
        if ornek.shape[0] < MIN_KAFES_ORNEK:
            return float("nan")
        adim, guc = _kafes_gucu(ornek)
        iyi = np.isfinite(guc) & (guc >= KAFES_VAR_ESIK)
        if int(iyi.sum()) < 3:
            return float("nan")
        return float(np.median(adim[iyi]))

    @staticmethod
    def _isi_haritasi(
        q_harita: np.ndarray,
        z_harita: np.ndarray,
        H: int,
        W: int,
        nch: int,
        ncw: int,
        hucre_blok: int,
        gecerli_hucre: int,
    ) -> np.ndarray:
        """Hücre bazlı sapma haritasını tam kare boyutuna taşır."""
        heatmap = np.zeros((H, W), dtype=np.float32)
        if nch < 2 or ncw < 2:
            return heatmap
        if gecerli_hucre >= MIN_GECERLI_HUCRE:
            gecerli = q_harita[np.isfinite(q_harita)]
            ortanca = float(np.median(gecerli))
            sapma = np.abs(q_harita - ortanca) / max(ortanca, 1.0)
            sapma = np.nan_to_num(sapma, nan=0.0)
            hucre_isi = np.clip(sapma / HARITA_REF_SAPMA, 0.0, 1.0).astype(np.float32)
        else:
            # Kafes okunamadıysa sıfıra-kuantize oranının bölgesel sapmasını göster.
            ortanca = float(np.median(z_harita))
            hucre_isi = normalize01(np.abs(z_harita - ortanca))
        kapsanan_h = nch * hucre_blok * BLOK
        kapsanan_w = ncw * hucre_blok * BLOK
        buyuk = cv2.resize(hucre_isi, (kapsanan_w, kapsanan_h), interpolation=cv2.INTER_CUBIC)
        buyuk = cv2.GaussianBlur(buyuk, (0, 0), sigmaX=max(2.0, hucre_blok * BLOK / 12.0))
        heatmap[:kapsanan_h, :kapsanan_w] = np.clip(buyuk, 0.0, 1.0)
        return heatmap


def _ornekle_hucre(a: np.ndarray, tavan: int) -> np.ndarray:
    """(nhucre, nblok, k) yığınını blok ekseninde `tavan`a indirir."""
    n = a.shape[1]
    if n <= tavan:
        return a
    return a[:, :: int(np.ceil(n / tavan))]
