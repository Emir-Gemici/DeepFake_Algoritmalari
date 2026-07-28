"""
Harmanlama sınırı kanalı — yüz değiştirmenin (face swap) dikiş izi.

Saldırının yapısı
-----------------
Deepfake'lerin ezici çoğunluğu görüntünün TAMAMINI üretmez. Üretilen ya da
başka bir kaynaktan alınan yüz, hedef kadraja **yumuşak bir maske ile
harmanlanır**:

    I_sonuc = M · I_uretilen + (1 − M) · I_hedef

`M` yüz ovalini kaplayan, kenarları bulanıklaştırılmış bir maskedir. Bu
işlemin gizlenemeyen matematiksel sonucu şudur: iki görüntünün **gürültü
parmak izi** (yüksek geçiren kalıntısının istatistiği) farklıdır — farklı
sensör, farklı sıkıştırma, farklı üretim zinciri. Harmanlama bu iki farklı
istatistiği maskenin geçiş bandı boyunca birbirine karıştırır ve kalıntı
enerjisinde **oval bir basamak** bırakır.

Gözle görünmez, çünkü harmanlama parlaklık ve rengi özenle eşler; ama
kalıntının enerjisi eşlenmez — kimse gürültüyü eşlemeye çalışmaz.

Ölçüm
-----
Yüz kutusundan bir elips türetilir ve her piksele **eliptik yarıçap** atanır:

    r(x,y) = sqrt( ((x−cx)/a)² + ((y−cy)/b)² )      r = 1  ⇔  yüz ovali

Kalıntının yerel enerjisi E = kutu_ortalama(R²) hesaplanır ve log E'nin
r'ye göre **radyal profili** çıkarılır. Üç bağımsız gösterge ölçülür:

Kritik ayrıntı: NE ölçülür, ne ölçülmez
---------------------------------------
İlk akla gelen ölçüm — "yüz ovalinde kalıntı ENERJİSİ basamak yapıyor mu" —
işe yaramaz, ve bunu varsaymak yerine ÖLÇTÜK (bkz. tools/kalibre_deepfake.py):
gerçek görüntülerde de, sahte görüntülerde de r≈1'de güçlü bir basamak
çıkıyor ve iki küme tamamen örtüşüyor (z değerleri 2..81 arasında, ayrım yok).
Sebep basit: yüz ile arka plan zaten FARKLI İÇERİKTİR — ten ile duvarın doku
enerjisi elbette farklıdır. Enerji basamağı içeriği ölçer, üretimi değil.

Ayrım için içerikten bağımsız bir büyüklük gerekir. Kullandığımız şey
kalıntının **spektral karakteridir**:

    K(x,y) = log10 E_ince(x,y) − log10 E_kaba(x,y),
    E_ince = yerel ortalama(R²_{σ=0.8}),  E_kaba = yerel ortalama(R²_{σ=3.2})

K, "bu bölgedeki yüksek frekans enerjisinin daha kaba ölçeğe oranı" — yani
gürültünün BEYAZLIĞIDIR. Bir içerik kenarı (çene hattı, saç sınırı) iki
ölçeği BİRLİKTE değiştirir, dolayısıyla K'yi değiştirmez. Buna karşılık farklı
bir üretim zincirinden gelen bir yama (farklı sensör, farklı yeniden
örnekleme, farklı gürültü giderme) K'yi değiştirir. Bu yüzden ölçtüğümüz
basamak K'nin basamağıdır, enerjininki değil.

Üç göstergeden ikisi skora girer:

1. **Karakter basamağı (ana kanıt).** K'nin eliptik yarıçapa göre profilinin
   r yönündeki türevi alınır; r ≈ 1 penceresindeki en büyük basamak,
   profilin GERİ KALANINDAKİ türev dalgalanmasının MAD ölçeğine bölünür.
   Ölçek MUTLAK BİR TABANLA sınırlandırılır (MAD_TABAN): aksi hâlde çok düz
   bir profilde payda sıfıra gider ve önemsiz bir kıpırtı devasa bir z üretir.

2. **Ölçek bozunumu uyumsuzluğu.** İç bölge (r<0.8) ve dış bölge (r>1.5) için
   Var(R_0.8)/Var(R_3.2) oranı ayrı ayrı hesaplanıp logaritmik farkı alınır.
   Bu, (1)'in bölgesel karşılığıdır: sınırın yerini değil, iki bölgenin
   üretim zincirinin farklı olup olmadığını söyler.

3. **Enerji uyumsuzluğu — ÖLÇÜLÜR AMA SKORA GİRMEZ.** Yukarıdaki nedenle:
   ölçümde gerçek ve sahte kümeleri örtüştü (gerçek 0.55–1.40, sahte
   0.01–0.74). Tanı amaçlı metrik olarak raporlanır, karara katılmaz.
   Ayırt etmeyen bir ölçüyü skora sokmak, kanıt uydurmaktır.

Neden mevcut kanallardan farklı
-------------------------------
* `residual` aynı kalıntıyı kullanır ama TEK bölgede, KÜRESEL dağılım
  momentlerini ölçer; burada ölçülen şey iki bölge ARASINDAKİ farktır ve
  sınırın geometrisidir.
* `dct_jpeg` bölgesel tutarsızlığı ölçer ama kuantalama adımı üzerinden —
  yani yalnızca JPEG izi VARSA çalışır. Bu kanal sıkıştırmadan bağımsızdır.
* `sensor_izi` de yüz/arka plan karşılaştırması yapar ama CFA periyodikliği
  üzerinden; o iz yeniden boyutlandırmayla silinir, buradaki enerji/bozunum
  farkı silinmez.

DÜRÜSTLÜK NOTU
--------------
Bu kanal yalnızca yüz bulunduğunda çalışır (`confidence=0` aksi hâlde).
Ayrıca gerçek bir fotoğrafta da yüz ile arka plan arasında doğal fark olur:
yüz odakta, arka plan bulanık olabilir (portre modu, sığ alan derinliği) —
bu tam olarak bu kanalın ölçtüğü şeyi taklit eder. Bu yüzden alan derinliği
şüphesi ayrıca sınanır ve tespit edilirse güven düşürülür. Kanalın gücü
oval basamağın KESKİNLİĞİNDEDİR: optik bulanıklık yumuşak ve kademeli
değişir, harmanlama maskesi ise sabit genişlikte bir geçiş bandı bırakır.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..dsp import yuksek_gecirgen
from ..io_utils import gri, sigmoid_esik
from ..types import SALDIRI_DEEPFAKE, AnalysisContext, ChannelResult

# --- kalıntı ölçekleri -----------------------------------------------------
ANA_SIGMA = 1.0
INCE_SIGMA, KABA_SIGMA = 0.8, 3.2  # ölçek bozunumu oranı (residual.py ile aynı tanım)
YEREL_PENCERE = 9  # yerel enerji için kutu süzgeç kenarı (tek sayı)

# --- eliptik radyal profil -------------------------------------------------
# Yüz kutusundan türetilen elips, kutuya içten teğettir. Profil r=0.30'dan
# başlar (burun/göz bölgesi; merkez çok az piksel içerir) ve r=2.00'de biter
# (kutu kenarının iki katı: arka planın sağlıklı bir örneği).
R_ALT, R_UST = 0.30, 2.00
BANT_SAYISI = 34  # ~0.05 adım: harmanlama geçiş bandı (tipik 0.05-0.15 r) çözülür
MIN_BANT_PIKSEL = 60  # bir bandın profile katılması için gereken en az piksel
# Basamağın aranacağı pencere. Harmanlama maskeleri yüz kutusuna tam oturmaz;
# uygulamalar ovali biraz büyütür ya da küçültür.
HALKA_ALT, HALKA_UST = 0.85, 1.40

# --- bölge tanımları -------------------------------------------------------
IC_UST = 0.80  # r < 0.80  -> yüzün iç çekirdeği
DIS_ALT = 1.50  # r > 1.50  -> arka plan
MIN_BOLGE_PIKSEL = 2000  # her iki bölgede de gereken en az piksel

# Türev ölçeğinin mutlak tabanı (dek). Çok düz bir profilde MAD sıfıra gider
# ve önemsiz bir kıpırtı sonsuz z üretirdi; bu taban ölçüm gürültüsünün
# gerçekçi alt sınırıdır (yerel enerji oranının kare-kare oynaklığı).
MAD_TABAN = 0.015

# ---------------------------------------------------------------------------
# EŞİKLER — tools/kalibre_deepfake.py ile ölçüldü
# ---------------------------------------------------------------------------
# (1) halka_karakter_z = r≈1 penceresindeki en büyük |K profili türevi| /
#     max(MAD ölçeği, MAD_TABAN)
#     ÖLÇÜLEN ARALIK (aynı taban görüntü üzerinde kontrollü karşılaştırma):
#       NEGATİF: kamera 0.76 | çift JPEG 0.97 | q92 1.02 | q75 1.03 |
#         ham doku 1.27 | q40 1.65
#       POZİTİF (kanalın hedefi — yüz yaması): yüz değiş.+jpeg85 4.15 |
#         yüz değiştirme 4.45
#       POZİTİF (tam kare manipülasyonu, harmanlama YOK): 4x bilinear 0.95 |
#         2x bilinear 1.14 | difüzyon 1.53 | 2x nearest 1.74 | 2x+jpeg80 1.81 |
#         transposed conv 2.72
#         -> bunlarda dikiş olmadığı için ateşlememesi DOĞRU davranıştır;
#            onları FFT ve kalıntı katmanları yakalar.
#     Eşik 3.00: negatif tavanının (1.65) ve dikişsiz pozitiflerin (2.72)
#     üstünde, hedef pozitiflerin (≥4.15) altında — iki kat boşluk var.
#
#     UYARI — mevcut `data/eval` seti bu kanalda 3.46-5.85 verir ve bu bir
#     hata değildir: o setin "gerçek" görüntüleri `tools/make_dataset.py`
#     içinde SERT KENARLI bir yüz maskesiyle (img[yuz_mask] = ...) üretilmiştir,
#     yani gerçekten birer kompozittir. Kanal orada var olan dikişi görüyor.
#     Deepfake değerlendirmesi için `tools/make_deepfake_dataset.py` içindeki
#     yumuşak geçişli negatifler kullanılmalıdır.
ESIK_HALKA_Z = 3.00
KESKINLIK_HALKA_Z = 1.30

# (2) bozunum_uyumsuzlugu = |ln( oran_iç / oran_dış )|,
#     oran = Var(R_0.8)/Var(R_3.2)
#     ÖLÇÜLEN ARALIK:
#       NEGATİF: q92 0.004 | q75 0.024 | kamera 0.042 | ham doku 0.046
#       POZİTİF: 2x nearest 0.009 | 2x bilinear 0.031 | 2x+jpeg80 0.105 |
#         4x bilinear 0.117 | difüzyon 0.217 | yüz değiş.+jpeg85 0.562 |
#         yüz değiştirme 0.713 | transposed conv 0.728
#     Eşik 0.25: negatif tavanının (0.046) çok üstünde, yüz yaması
#     örneklerinin (≥0.562) altında.
ESIK_BOZUNUM = 0.25
KESKINLIK_BOZUNUM = 8.0

# --- füzyon ----------------------------------------------------------------
# Karakter basamağı sınırın YERİNİ de doğrular (yüz ovaline oturuyor mu),
# bu yüzden daha spesifiktir. Bölgesel bozunum farkı onu destekler.
# `enerji_uyumsuzlugu` bilinçli olarak DIŞARIDADIR (bkz. modül açıklaması).
AGIRLIK_HALKA = 0.65
AGIRLIK_BOZUNUM = 0.35

# --- güven -----------------------------------------------------------------
GUVEN_TABAN = 0.90
MIN_YUZ_KENAR = 96.0  # bunun altında elips profili çok az bant doldurur
IYI_YUZ_KENAR = 220.0
# Alan derinliği (portre modu) şüphesi: arka plan kalıntısı yüzünkinden çok
# daha ZAYIF ve aynı zamanda kaba ölçekte de zayıfsa, bu optik bulanıklıktır,
# harmanlama değil. Harmanlamada fark tipik olarak TERS yöndedir (üretilen yüz
# arka plandan daha temizdir).
ALAN_DERINLIGI_CARPANI = 0.50
GUVEN_VIDEO_CARPANI = 0.90
MIN_KONTRAST = 14.0


def _eliptik_yaricap(sekil: tuple[int, int], bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Her piksel için eliptik yarıçap r; r=1 yüz kutusunun içteğet elipsidir."""
    H, W = sekil
    x, y, w, h = bbox
    cx, cy = x + w / 2.0, y + h / 2.0
    a, b = max(w / 2.0, 1.0), max(h / 2.0, 1.0)
    yy = (np.arange(H, dtype=np.float32) - cy) / b
    xx = (np.arange(W, dtype=np.float32) - cx) / a
    return np.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2).astype(np.float32)


def _radyal_profil(log_e: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log E'nin eliptik yarıçapa göre ortalama profili ve bant merkezleri."""
    icinde = (r >= R_ALT) & (r < R_UST)
    adim = (R_UST - R_ALT) / BANT_SAYISI
    indeks = np.clip(((r - R_ALT) / adim).astype(np.int32), 0, BANT_SAYISI - 1)
    duz_i = indeks[icinde].ravel()
    duz_v = log_e[icinde].ravel().astype(np.float64)
    toplam = np.bincount(duz_i, weights=duz_v, minlength=BANT_SAYISI)
    adet = np.bincount(duz_i, minlength=BANT_SAYISI).astype(np.float64)
    profil = np.where(adet >= MIN_BANT_PIKSEL, toplam / np.maximum(adet, 1.0), np.nan)
    merkez = R_ALT + (np.arange(BANT_SAYISI) + 0.5) * adim
    return merkez, profil


def _halka_basamagi(merkez: np.ndarray, profil: np.ndarray) -> tuple[float, float]:
    """
    Halka penceresindeki en büyük basamağın z değeri ve konumu.

    Türev, profilin geri kalanındaki türev dalgalanmasının MAD ölçeğine
    bölünür: "yüzün kenarındaki basamak, profilin normal oynaklığına göre ne
    kadar sıra dışı" sorusu. Ölçek MAD_TABAN ile alttan sınırlanır — düz bir
    profilde payda sıfıra gidip z'yi patlatmasın. NaN bantlar (yeterli piksel
    toplanamayan) atlanır.
    """
    gecerli = np.isfinite(profil)
    if int(np.count_nonzero(gecerli)) < 8:
        return float("nan"), float("nan")
    m = merkez[gecerli]
    p = profil[gecerli]
    turev = np.diff(p)
    orta = 0.5 * (m[:-1] + m[1:])
    if turev.size < 6:
        return float("nan"), float("nan")

    halka = (orta >= HALKA_ALT) & (orta <= HALKA_UST)
    disari = ~halka
    if int(np.count_nonzero(halka)) < 1 or int(np.count_nonzero(disari)) < 4:
        return float("nan"), float("nan")

    taban = turev[disari]
    med = float(np.median(taban))
    olcek = max(float(np.median(np.abs(taban - med))) * 1.4826, MAD_TABAN)
    z = np.abs(turev[halka] - med) / olcek
    en_iyi = int(np.argmax(z))
    return float(z[en_iyi]), float(orta[halka][en_iyi])


def _bolge_olcumleri(
    kalintilar: dict[float, np.ndarray], maske: np.ndarray
) -> tuple[float, float, int]:
    """Bir bölgenin (varyans, ölçek bozunumu oranı, piksel sayısı) üçlüsü."""
    adet = int(np.count_nonzero(maske))
    if adet < MIN_BOLGE_PIKSEL:
        return float("nan"), float("nan"), adet
    var_ana = float(np.var(kalintilar[ANA_SIGMA][maske]))
    var_ince = float(np.var(kalintilar[INCE_SIGMA][maske]))
    var_kaba = float(np.var(kalintilar[KABA_SIGMA][maske]))
    oran = float(var_ince / (var_kaba + 1e-9))
    return var_ana, oran, adet


def harman_olcumleri(bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> dict[str, float]:
    """
    Harmanlama sınırı göstergelerini çıkarır (saf ölçüm; eşik/skor yok).

    `tools/kalibre_deepfake.py` bunu doğrudan çağırır.
    """
    g = (gri(bgr) if bgr.ndim == 3 else bgr).astype(np.float32)
    H, W = g.shape[:2]
    kalintilar = {s: yuksek_gecirgen(g, s) for s in (INCE_SIGMA, ANA_SIGMA, KABA_SIGMA)}
    r = _eliptik_yaricap((H, W), bbox)

    def _yerel_enerji(sigma: float) -> np.ndarray:
        return cv2.boxFilter(
            kalintilar[sigma] ** 2, cv2.CV_32F, (YEREL_PENCERE, YEREL_PENCERE),
            normalize=True, borderType=cv2.BORDER_REFLECT,
        )

    log_e = np.log10(_yerel_enerji(ANA_SIGMA) + 1e-4)
    # Spektral karakter K: iki ölçeğin enerji ORANI. İçerik kenarı iki ölçeği
    # birlikte değiştirdiği için K'yi değiştirmez; farklı bir üretim zinciri
    # değiştirir. Ayrımın taşıyıcısı budur (bkz. modül açıklaması).
    karakter = np.log10(_yerel_enerji(INCE_SIGMA) + 1e-4) - np.log10(
        _yerel_enerji(KABA_SIGMA) + 1e-4
    )

    merkez, karakter_profili = _radyal_profil(karakter, r)
    halka_z, halka_r = _halka_basamagi(merkez, karakter_profili)
    # Enerji basamağı yalnızca TANI amaçlı ölçülür; skora girmez.
    _merkez_e, enerji_profili = _radyal_profil(log_e, r)
    halka_enerji_z, _ = _halka_basamagi(_merkez_e, enerji_profili)

    var_ic, oran_ic, n_ic = _bolge_olcumleri(kalintilar, r < IC_UST)
    # Dış bölge: yüz kadrajı doldurduğunda (selfie/portre kadrajı) r>1.5
    # bölgesi kareye sığmaz. Sınırı kademeli olarak içeri çekeriz; hiçbiri
    # yeterli piksel vermezse ölçüm yapılmaz. Sınırı 1.15'in altına indirmeyiz:
    # orası artık arka plan değil, harmanlama geçiş bandının kendisidir.
    var_dis, oran_dis, n_dis = float("nan"), float("nan"), 0
    dis_sinir = float("nan")
    for esik in (DIS_ALT, 1.30, 1.15):
        var_dis, oran_dis, n_dis = _bolge_olcumleri(kalintilar, r > esik)
        if n_dis >= MIN_BOLGE_PIKSEL:
            dis_sinir = esik
            break

    if np.isfinite(var_ic) and np.isfinite(var_dis) and var_ic > 0 and var_dis > 0:
        enerji_uyumsuzlugu = float(abs(np.log10(var_ic / var_dis)))
        enerji_imzali = float(np.log10(var_ic / var_dis))
    else:
        enerji_uyumsuzlugu = enerji_imzali = float("nan")

    if np.isfinite(oran_ic) and np.isfinite(oran_dis) and oran_ic > 0 and oran_dis > 0:
        bozunum_uyumsuzlugu = float(abs(np.log(oran_ic / oran_dis)))
    else:
        bozunum_uyumsuzlugu = float("nan")

    return {
        "halka_z": halka_z,
        "halka_yaricapi": halka_r,
        "halka_enerji_z": halka_enerji_z,  # tanı amaçlı: skora GİRMEZ
        "enerji_uyumsuzlugu": enerji_uyumsuzlugu,  # tanı amaçlı: skora GİRMEZ
        "enerji_imzali": enerji_imzali,
        "bozunum_uyumsuzlugu": bozunum_uyumsuzlugu,
        "ic_kalinti_varyansi": var_ic,
        "dis_kalinti_varyansi": var_dis,
        "ic_olcek_orani": oran_ic,
        "dis_olcek_orani": oran_dis,
        "ic_piksel": float(n_ic),
        "dis_piksel": float(n_dis),
        "dis_bolge_siniri": dis_sinir,
    }


@kanal_kaydet
class BlendChannel(BaseChannel):
    """Yüz ovali boyunca gürültü parmak izi süreksizliğini (dikiş izini) arar."""

    name = "harman_siniri"
    requires_video = False
    default_weight = 1.4
    aciklama = (
        "Eliptik yarıçapa göre kalıntı enerjisi profili çıkararak yüz ovalinde "
        "harmanlama basamağını, ayrıca yüz/arka plan gürültü istatistiği "
        "uyumsuzluğunu ölçer."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        bgr = kare.bgr
        H, W = bgr.shape[:2]

        if kare.face_bbox is None:
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                attack_hint=SALDIRI_DEEPFAKE,
                error="yüz bulunamadı; harmanlama sınırı tanımsız",
                metrics={"genislik": float(W), "yukseklik": float(H)},
            )

        bbox = kare.face_bbox
        yuz_kenar = float(min(bbox[2], bbox[3]))
        olcumler = harman_olcumleri(bgr, bbox)
        olcumler.update({"yuz_kenar_px": yuz_kenar, "genislik": float(W), "yukseklik": float(H)})

        olculebilir = np.isfinite(olcumler["halka_z"]) or np.isfinite(olcumler["enerji_uyumsuzlugu"])
        if not olculebilir:
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[
                    "Yüz elipsi kadraja sığmıyor ya da arka plan bölgesi çok küçük; "
                    f"iç {int(olcumler['ic_piksel'])} px, dış {int(olcumler['dis_piksel'])} px."
                ],
                metrics=olcumler,
                attack_hint=SALDIRI_DEEPFAKE,
            )

        # --- alt skorlar ------------------------------------------------------
        skor_halka = (
            sigmoid_esik(olcumler["halka_z"], ESIK_HALKA_Z, KESKINLIK_HALKA_Z)
            if np.isfinite(olcumler["halka_z"])
            else float("nan")
        )
        skor_bozunum = (
            sigmoid_esik(olcumler["bozunum_uyumsuzlugu"], ESIK_BOZUNUM, KESKINLIK_BOZUNUM)
            if np.isfinite(olcumler["bozunum_uyumsuzlugu"])
            else float("nan")
        )

        # Ölçülemeyen terim karara katılmaz (ağırlığı düşürülür), uydurulmaz.
        cift = [
            (skor_halka, AGIRLIK_HALKA),
            (skor_bozunum, AGIRLIK_BOZUNUM),
        ]
        gecerli = [(s, a) for s, a in cift if np.isfinite(s)]
        toplam_agirlik = sum(a for _s, a in gecerli)
        skor = float(sum(s * a for s, a in gecerli) / toplam_agirlik) if toplam_agirlik > 0 else 0.0

        # --- güven ------------------------------------------------------------
        notlar: list[str] = []
        guven = GUVEN_TABAN
        guven *= float(
            np.clip((yuz_kenar - MIN_YUZ_KENAR) / (IYI_YUZ_KENAR - MIN_YUZ_KENAR), 0.25, 1.0)
        )
        if yuz_kenar < IYI_YUZ_KENAR:
            notlar.append(f"yüz kutusu {yuz_kenar:.0f}px (ideal ≥{IYI_YUZ_KENAR:.0f}px)")
        guven *= float(np.clip(toplam_agirlik, 0.5, 1.0))
        if ctx.video_mu or str(ctx.meta.get("tur", "")) == "video":
            guven *= GUVEN_VIDEO_CARPANI

        kontrast = float((gri(bgr) if bgr.ndim == 3 else bgr).std())
        if kontrast < MIN_KONTRAST:
            guven *= float(np.clip(kontrast / MIN_KONTRAST, 0.25, 1.0))
            notlar.append(f"kadraj kontrastı düşük (std {kontrast:.1f})")

        # Alan derinliği (portre modu) ayrımı: arka plan HEM ana ölçekte HEM
        # kaba ölçekte zayıfsa bu optik bulanıklıktır. Harmanlamada beklenen
        # yön tersidir (üretilen yüz arka plandan DAHA TEMİZDİR).
        alan_derinligi = bool(
            np.isfinite(olcumler["enerji_imzali"])
            and olcumler["enerji_imzali"] > 0.0  # iç > dış: arka plan bulanık
            and np.isfinite(olcumler["ic_olcek_orani"])
            and np.isfinite(olcumler["dis_olcek_orani"])
            and olcumler["dis_olcek_orani"] < olcumler["ic_olcek_orani"] * 0.6
        )
        if alan_derinligi:
            guven *= ALAN_DERINLIGI_CARPANI
            notlar.append("sığ alan derinliği (portre modu) şüphesi")
        guven = float(np.clip(guven, 0.0, 1.0))

        # --- kanıt ------------------------------------------------------------
        kanit: list[str] = []
        if np.isfinite(skor_halka) and skor_halka >= 0.5:
            kanit.append(
                f"Yüz ovalinde (r={olcumler['halka_yaricapi']:.2f}) kalıntının spektral "
                f"karakteri z={olcumler['halka_z']:.1f} gücünde basamak yapıyor "
                f"(eşik {ESIK_HALKA_Z:.1f}); içerik kenarı iki ölçeği birlikte değiştirir, "
                "burada oran kırılıyor — harmanlama maskesinin geçiş bandı."
            )
        elif np.isfinite(olcumler["halka_z"]):
            kanit.append(
                f"Yüz ovali boyunca kalıntının spektral karakteri sürekli (halka basamağı z="
                f"{olcumler['halka_z']:.1f} < {ESIK_HALKA_Z:.1f}); dikiş izi yok."
            )
        if np.isfinite(skor_bozunum):
            kanit.append(
                f"Yüz/arka plan ölçek bozunumu farkı {olcumler['bozunum_uyumsuzlugu']:.2f} nat "
                f"(iç {olcumler['ic_olcek_orani']:.3f} / dış {olcumler['dis_olcek_orani']:.3f}, "
                f"eşik {ESIK_BOZUNUM:.2f}): "
                + (
                    "iki bölge farklı üretim zinciri taşıyor."
                    if skor_bozunum >= 0.5
                    else "iki bölge aynı gürültü karakterini paylaşıyor."
                )
            )
        if notlar:
            kanit.append("Ölçüm koşulu: " + ", ".join(notlar) + "; güven düşürüldü.")

        olcumler.update(
            {
                "skor_halka": float(skor_halka),
                "skor_bozunum": float(skor_bozunum),
                "alan_derinligi_suphesi": 1.0 if alan_derinligi else 0.0,
                "kontrast_std": kontrast,
            }
        )

        return ChannelResult(
            name=self.name,
            attack_score=skor,
            confidence=guven,
            evidence=kanit[:3],
            metrics=olcumler,
            heatmap=self._isi_haritasi(bgr, bbox, skor),
            attack_hint=SALDIRI_DEEPFAKE,
        )

    @staticmethod
    def _isi_haritasi(bgr: np.ndarray, bbox: tuple[int, int, int, int], skor: float) -> np.ndarray:
        """
        Kalıntının SPEKTRAL KARAKTERİNDEKİ yerel süreksizliği, yüz ovali
        çevresine odaklanmış biçimde gösterir.

        |∇K| haritası (K = log E_ince − log E_kaba), r=1 çevresinde tepe yapan
        bir halka penceresiyle çarpılır. Skorda olduğu gibi burada da enerji
        değil KARAKTER kullanılır: aksi hâlde her doğal çene hattı ve saç
        sınırı kırmızı yanar ve harita kanıt değil süs olurdu.
        """
        H, W = bgr.shape[:2]
        g = (gri(bgr) if bgr.ndim == 3 else bgr).astype(np.float32)

        def _yerel_enerji(sigma: float) -> np.ndarray:
            return cv2.boxFilter(
                yuksek_gecirgen(g, sigma) ** 2, cv2.CV_32F,
                (YEREL_PENCERE, YEREL_PENCERE), normalize=True,
                borderType=cv2.BORDER_REFLECT,
            )

        karakter = np.log10(_yerel_enerji(INCE_SIGMA) + 1e-4) - np.log10(
            _yerel_enerji(KABA_SIGMA) + 1e-4
        )
        karakter = cv2.GaussianBlur(karakter, (0, 0), 3.0)
        gx = cv2.Sobel(karakter, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(karakter, cv2.CV_32F, 0, 1, ksize=3)
        buyukluk = cv2.magnitude(gx, gy)

        r = _eliptik_yaricap((H, W), bbox)
        # Halka penceresi: r=1'de 1, HALKA sınırlarında ~0.6, uzakta hızla söner.
        pencere = np.exp(-(((r - 1.0) / 0.28) ** 2)).astype(np.float32)

        ham = buyukluk * pencere
        ust = float(np.percentile(ham, 99.5))
        if ust < 1e-9:
            return np.zeros((H, W), dtype=np.float32)
        harita = np.clip(ham / ust, 0.0, 1.0)
        harita = cv2.GaussianBlur(harita, (0, 0), max(2.0, min(H, W) * 0.006))
        harita *= 0.35 + 0.65 * float(np.clip(skor, 0.0, 1.0))
        return np.clip(harita, 0.0, 1.0).astype(np.float32)
