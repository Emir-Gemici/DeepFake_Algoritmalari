"""
Sensör izi (CFA / demosaic) kanalı — "bu görüntü hiç bir kameradan geçti mi?"

Fiziksel gerekçe
----------------
Tek sensörlü her dijital kamera (telefon dahil) rengi bir **renk süzgeç
dizisi** (Color Filter Array, tipik olarak Bayer RGGB) arkasından örnekler:
her piksel kuyusu ışığın YALNIZCA bir bileşenini ölçer.

    R G R G          yeşil, 2x2 hücrenin İKİ köşesinde örneklenir
    G B G B          (çapraz/quincunx düzen); kırmızı ve mavi birer köşede.
    R G R G
    G B G B

Eksik iki yeşil değer sonradan **demosaic** ile komşulardan hesaplanır. Bu
işlemin kaçınılmaz matematiksel sonucu şudur: enterpolasyonla ÜRETİLEN
piksellerde, komşulardan yapılan tahminin hatası yapısal olarak küçüktür —
çünkü o piksel zaten komşularının bir doğrusal bileşimidir. Gerçekten
ÖLÇÜLEN piksellerde ise tahmin hatası sahnenin gerçek ince dokusunu taşır ve
büyüktür.

Dolayısıyla tahmin hatası

    e = G − K * G ,      K = (1/4)·[[0,1,0],[1,0,1],[0,1,0]]

2x2 ızgarada **periyot-2 bir enerji deseni** taşır. Yeşilin çapraz düzeni
yüzünden anlamlı ayrım dört faz değil, iki ÇAPRAZ GRUPTUR:

    A = {(0,0), (1,1)}        B = {(0,1), (1,0)}

Ölçtüğümüz büyüklük bu iki grubun enerji karşıtlığıdır:

    cfa_kontrast = |E_A − E_B| / (E_A + E_B)

Not: bu nicelik, e² haritasının Nyquist-çapraz bileşeninin ta kendisidir —
ortalama( e² · (−1)^(x+y) ) — yani ayrı bir FFT'ye gerek yoktur; ölçüm
doğrudan spektrumun (1/2, 1/2) noktasındaki genliktir.

Neden deepfake'i ele verir
--------------------------
Bir üretici ağın (GAN, difüzyon) ürettiği yüz hiçbir CFA'dan geçmemiştir:
tüm renk kanalları her pikselde tam olarak hesaplanır. Yüz değiştirilmiş bir
kadrajda arka plan kameranın CFA izini taşırken üretilen yüz bölgesi
TAŞIMAZ — bu yüzden kanal hem küresel gücü hem de **yüz/arka plan farkını**
ölçer; ikincisi tek başına çok daha suçlayıcıdır.

Ölçümün ikinci ayağı **faz tutarlılığıdır**. Gerçek bir CFA izinde hangi
grubun baskın olduğu kadrajın HER YERİNDE aynıdır (ızgara sensöre sabittir).
Gürültüden doğan sahte bir kontrast ise bloktan bloğa yön değiştirir. Bu
yüzden güç, kontrast ile tutarlılığın çarpımıdır:

    cfa_gucu = medyan_blok(kontrast) · max(0, 2·tutarlılık − 1)

NEDEN "İZ YOK" TEK BAŞINA SKORLANMAZ — ölçümle verilmiş karar
-------------------------------------------------------------
İlk tasarımda küresel CFA yokluğu doğrudan saldırı skoruna giriyordu. Bunu
ölçtük (tools/kalibre_deepfake.py) ve terk ettik. Ölçülen `cfa_gucu`:

    gerçek kamera (demosaic)      0.998
    kamera + JPEG q92             0.332
    kamera + JPEG q75             0.027   <-- iz pratikte silinmiş
    kamera + JPEG q40             0.008
    kamera + çift JPEG            0.012
    2x büyütülmüş (üretim izi)    0.001
    difüzyon benzeri              0.379

Yani **sıradan bir q75 JPEG, izi üretilmiş bir görüntüyle aynı seviyeye
indiriyor.** Yokluğu skorlamak, her sosyal medya fotoğrafını deepfake ilan
etmek olurdu — kabul edilemez bir yanlış pozitif kaynağı.

Kanalın skoru bu yüzden tek bir şeye dayanır: **yüz bölgesi ile arka plan
arasındaki CFA gücü farkına.** Bu ölçüm sıkıştırmadan bağımsızdır, çünkü
kadrajın iki bölgesi de AYNI kodlayıcıdan, AYNI kalitede geçmiştir; fark
ancak içerikten, yani yüzün başka bir yerden gelmiş olmasından doğabilir.

Küresel güç yine ölçülür ve iki iş görür:
  * **kapı**: arka planda ölçülebilir bir iz YOKSA karşılaştırma anlamsızdır;
    kanal skor üretmez ve güvenini düşürür ("göremedik" ≠ "yok"),
  * **bağlam**: kanıt cümlesinde raporlanır (görüntünün sensör geçmişi var mı).

Bu, kanalın kapsamını daraltır ama söylediğini gerçekten söyleyebilir kılar.

Literatür
---------
- Popescu & Farid, "Exposing Digital Forgeries in Color Filter Array
  Interpolated Images", IEEE TSP 2005 — periyodik enterpolasyon korelasyonu.
- Ferrara, Bianchi, De Rosa, Piva, "Image Forgery Localization via
  Fine-Grained Analysis of CFA Artifacts", IEEE TIFS 2012 — yerel CFA
  gücünün blok bazlı ölçümü ve sahtecilik haritası.
- Kirchner, "Efficient Estimation of CFA Pattern Configuration in Digital
  Camera Images", 2010 — faz/örüntü kestirimi.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..dsp import yuksek_gecirgen
from ..io_utils import sigmoid_esik
from ..types import SALDIRI_DEEPFAKE, AnalysisContext, ChannelResult

# --- ölçüm ızgarası --------------------------------------------------------
# Blok kenarı 32 px: içinde 16x16 faz örneği kalır (istatistik için yeterli),
# CFA fazının kadraj boyunca sabit olduğunu doğrulayacak kadar da çok blok
# üretir. Blok başlangıçları çift sayı olduğu için faz hizası korunur.
BLOK = 32
MIN_BLOK_SAYISI = 9  # 3x3'ten az blokta "tutarlılık" ölçmek anlamsız
# Bloğun ölçüme katılması için gereken en az kalıntı enerjisi: düz gökyüzü ya
# da tek renk duvarda e ≈ 0 olur ve kontrast paydası sıfıra yaklaşıp gürültüyü
# şişirir. Değer 8 bit ölçeğinde tahmin hatası varyansıdır.
MIN_BLOK_ENERJI = 0.35

# Demosaic tahmin çekirdeği: 4 komşunun ortalaması (bilinear'ın çekirdeği).
TAHMIN_CEKIRDEGI = np.array(
    [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32
)

# ---------------------------------------------------------------------------
# EŞİKLER — tools/kalibre_deepfake.py ile ölçüldü
# ---------------------------------------------------------------------------
# (1) KAPI: arka planda karşılaştırmayı anlamlı kılacak kadar iz var mı?
#     ÖLÇÜLEN (arka plan cfa_gucu): kamera 0.998 | q92 0.345-0.361 |
#     q75 0.029-0.032 | q40 0.006-0.007 | çift JPEG 0.008-0.012 |
#     üretilmiş/büyütülmüş 0.0003-0.0025 | CFA'sız ham doku 0.003.
#
#     Eşik 0.50 — ve BİLİNÇLİ OLARAK YÜKSEK. Ölçümde q92'de bile yüz/arka plan
#     farkının 0.24-0.57'ye çıktığını gördük; yani JPEG'in içerik-uyarlamalı
#     kuantalaması izi kadrajın iki bölgesinde FARKLI ölçüde siliyor. Bu, "aynı
#     sıkıştırma → aynı bozulma" varsayımını kırar ve q92 kalitesinde bir
#     kamera fotoğrafını sahte gösterirdi. Kapıyı 0.50'ye koymak kanalın
#     kapsamını "izi güçlü biçimde korunmuş görüntüler"e daraltır; dar ama
#     DOĞRU bir kapsam, geniş ama yanlış olana yeğdir.
ESIK_IZ_VAR = 0.50

# (2) yuz_arkaplan_farki = |cfa_gucu(arka plan) − cfa_gucu(yüz)| / toplam
#     Tek skorlanan gösterge. 0'a yakın: iki bölge aynı sensör geçmişini
#     paylaşıyor. 1'e yakın: bölgelerden biri CFA izi taşırken diğeri hiç
#     taşımıyor — yüz bu kameradan gelmiyor.
#     ÖLÇÜLEN ARALIK (yalnızca kapıyı geçen örnekler):
#       NEGATİF: gerçek kamera 0.0007 ve 0.0107
#       POZİTİF: yüz değiştirme 0.573 ve 0.728
#       (kapıyı geçen üçüncü örnek transposed conv 0.042-0.065: tam kare
#        manipülasyonu, yüz yaması yok — kanalın düşük skor vermesi DOĞRU.)
#     İki küme arasında iki büyüklük mertebesi boşluk var; eşik ortaya kondu.
ESIK_YUZ_FARKI = 0.30
KESKINLIK_YUZ_FARKI = 12.0

# --- güven -----------------------------------------------------------------
GUVEN_TABAN = 0.85
MIN_KENAR = 192  # bunun altında yeterli blok çıkmaz
IYI_KENAR = 512.0
# CFA izini görebilmek için görüntüde ince doku olmalı. Kalıntı std'si bu
# değerin altındaysa iz VARSA BİLE ölçülemez: "yok" değil "göremedik" deriz.
GORULEBILIR_KALINTI_STD = 1.2
GUVEN_VIDEO_CARPANI = 0.55  # video kodekleri CFA izini büyük ölçüde siler
YUZ_PAYI = 0.10
MIN_YUZ_BLOK = 4  # yüz bölgesinden gereken en az blok sayısı

# --- ısı haritası ----------------------------------------------------------
ISI_TABAN = 0.30


def _cift_kirp(a: np.ndarray) -> np.ndarray:
    """Diziyi çift satır/sütuna kırpar (faz ayrıştırması için gerekli)."""
    h, w = a.shape[:2]
    return a[: h - (h % 2), : w - (w % 2)]


def faz_enerjileri(e2: np.ndarray) -> np.ndarray:
    """
    e² haritasını 2x2 fazlara ayırıp blok bazlı ortalama enerjileri döndürür.

    Dönüş: (4, bh, bw) — sıra [(0,0), (0,1), (1,0), (1,1)].
    Blok kenarı görüntü uzayında BLOK, faz uzayında BLOK/2'dir.
    """
    e2 = _cift_kirp(e2)
    yarim = BLOK // 2
    h2, w2 = e2.shape[0] // 2, e2.shape[1] // 2
    bh, bw = h2 // yarim, w2 // yarim
    if bh < 1 or bw < 1:
        return np.zeros((4, 0, 0), dtype=np.float64)
    cikti = np.empty((4, bh, bw), dtype=np.float64)
    for k, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        faz = e2[dy::2, dx::2][: bh * yarim, : bw * yarim]
        cikti[k] = faz.reshape(bh, yarim, bw, yarim).mean(axis=(1, 3))
    return cikti


def cfa_olcumleri(bgr: np.ndarray, maske: np.ndarray | None = None) -> dict[str, float]:
    """
    Bir görüntüden (ya da maskelenmiş bölgesinden) CFA izi göstergeleri.

    `maske` verilirse (blok ızgarasıyla aynı çözünürlükte DEĞİL, tam kare
    boyutunda bool dizi) yalnızca merkezi o maskeye düşen bloklar sayılır.
    Saf ölçüm: eşik/skor yok.
    """
    yesil = bgr[:, :, 1].astype(np.float32) if bgr.ndim == 3 else bgr.astype(np.float32)
    tahmin = cv2.filter2D(yesil, cv2.CV_32F, TAHMIN_CEKIRDEGI, borderType=cv2.BORDER_REFLECT)
    e = yesil - tahmin
    e2 = (e * e).astype(np.float64)

    enerjiler = faz_enerjileri(e2)  # (4, bh, bw)
    if enerjiler.shape[1] == 0:
        return _bos_olcum()

    # Çapraz gruplar: yeşil quincunx düzeninde örneklendiği için ayrım burada.
    grup_a = 0.5 * (enerjiler[0] + enerjiler[3])  # (0,0) + (1,1)
    grup_b = 0.5 * (enerjiler[1] + enerjiler[2])  # (0,1) + (1,0)
    toplam = grup_a + grup_b

    gecerli = toplam > MIN_BLOK_ENERJI
    if maske is not None:
        gecerli &= _blok_maskesi(maske, enerjiler.shape[1], enerjiler.shape[2])
    blok_sayisi = int(np.count_nonzero(gecerli))
    if blok_sayisi < MIN_BLOK_SAYISI:
        olcum = _bos_olcum()
        olcum["cfa_blok_sayisi"] = float(blok_sayisi)
        olcum["kalinti_std"] = float(yuksek_gecirgen(yesil, 1.0).std())
        return olcum

    imzali = (grup_a[gecerli] - grup_b[gecerli]) / np.maximum(toplam[gecerli], 1e-12)
    kontrast = float(np.median(np.abs(imzali)))
    # Faz tutarlılığı: blokların kaçı küresel baskın grupla aynı işareti veriyor.
    baskin_isaret = 1.0 if float(np.median(imzali)) >= 0.0 else -1.0
    tutarlilik = float(np.mean(np.sign(imzali) == baskin_isaret))
    guc = float(kontrast * max(0.0, 2.0 * tutarlilik - 1.0))

    # Dört fazın tam kontrastı (tanı amaçlı; X-Trans gibi Bayer dışı düzenler
    # burada görünür ama çapraz grup ölçümünde görünmez).
    dort_faz = np.array([float(np.median(enerjiler[k][gecerli])) for k in range(4)])
    faz_kontrasti = float(
        (dort_faz.max() - dort_faz.min()) / max(dort_faz.max() + dort_faz.min(), 1e-12)
    )

    return {
        "cfa_gucu": guc,
        "cfa_kontrast": kontrast,
        "cfa_faz_tutarliligi": tutarlilik,
        "cfa_dort_faz_kontrasti": faz_kontrasti,
        "cfa_blok_sayisi": float(blok_sayisi),
        "kalinti_std": float(yuksek_gecirgen(yesil, 1.0).std()),
    }


def _bos_olcum() -> dict[str, float]:
    return {
        "cfa_gucu": float("nan"),
        "cfa_kontrast": float("nan"),
        "cfa_faz_tutarliligi": float("nan"),
        "cfa_dort_faz_kontrasti": float("nan"),
        "cfa_blok_sayisi": 0.0,
        "kalinti_std": float("nan"),
    }


def _blok_maskesi(maske: np.ndarray, bh: int, bw: int) -> np.ndarray:
    """Tam kare boyutundaki bool maskeyi blok ızgarasına indirger."""
    kucuk = cv2.resize(maske.astype(np.uint8), (bw, bh), interpolation=cv2.INTER_AREA)
    return kucuk > 0


def _yuz_maskesi(kare, H: int, W: int) -> np.ndarray | None:
    """Yüz kutusunu (payla) kaplayan bool maske; kutu yoksa None."""
    if kare.face_bbox is None:
        return None
    x, y, w, h = kare.face_bbox
    dx, dy = int(w * YUZ_PAYI), int(h * YUZ_PAYI)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(W, x + w + dx), min(H, y + h + dy)
    if x1 - x0 < BLOK * 2 or y1 - y0 < BLOK * 2:
        return None
    maske = np.zeros((H, W), dtype=bool)
    maske[y0:y1, x0:x1] = True
    return maske


@kanal_kaydet
class CfaChannel(BaseChannel):
    """Bayer CFA / demosaic izinin varlığını ve bölgesel tutarlılığını ölçer."""

    name = "sensor_izi"
    requires_video = False
    default_weight = 1.3
    aciklama = (
        "Demosaic tahmin hatasının periyot-2 çapraz grup kontrastıyla kamera "
        "sensörü (CFA) izini ölçer; skoru yüz ile arka plan arasındaki iz "
        "farkına dayanır (sıkıştırmadan bağımsız), izin küresel yokluğunu tek "
        "başına kanıt saymaz."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        bgr = kare.bgr
        H, W = bgr.shape[:2]
        yuz_var = kare.face_bbox is not None

        if min(H, W) < MIN_KENAR:
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                attack_hint=SALDIRI_DEEPFAKE,
                error=f"görüntü CFA analizi için çok küçük ({W}x{H}, en az {MIN_KENAR}px kenar)",
                metrics={"genislik": float(W), "yukseklik": float(H)},
            )

        kuresel = cfa_olcumleri(bgr)
        olcumler: dict[str, float] = dict(kuresel)
        olcumler.update({"genislik": float(W), "yukseklik": float(H), "yuz_bulundu": float(yuz_var)})

        if not np.isfinite(kuresel["cfa_gucu"]):
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[
                    "Kadrajda CFA ölçümü için yeterli dokulu blok yok "
                    f"({int(kuresel['cfa_blok_sayisi'])} blok); sensör izi ölçülemedi."
                ],
                metrics=olcumler,
                attack_hint=SALDIRI_DEEPFAKE,
            )

        # --- yüz / arka plan karşılaştırması ---------------------------------
        yuz_farki = float("nan")
        yuz_guc = arkaplan_guc = float("nan")
        maske = _yuz_maskesi(kare, H, W)
        if maske is not None:
            ic = cfa_olcumleri(bgr, maske)
            dis = cfa_olcumleri(bgr, ~maske)
            if (
                np.isfinite(ic["cfa_gucu"])
                and np.isfinite(dis["cfa_gucu"])
                and ic["cfa_blok_sayisi"] >= MIN_YUZ_BLOK
            ):
                yuz_guc = float(ic["cfa_gucu"])
                arkaplan_guc = float(dis["cfa_gucu"])
                payda = yuz_guc + arkaplan_guc
                if payda > 1e-9:
                    yuz_farki = float(abs(arkaplan_guc - yuz_guc) / payda)

        # --- KAPI: karşılaştırma anlamlı mı? ----------------------------------
        # Arka planda ölçülebilir bir CFA izi yoksa "yüzde iz yok" demek bilgi
        # taşımaz — kadrajın tamamında yoktur ve bunun masum nedenleri vardır
        # (yeniden boyutlandırma, q75 altı JPEG, ekran görüntüsü). Kanal bu
        # durumda kanıt ÜRETMEZ: confidence=0 ile karardan tamamen çekilir.
        iz_var = bool(np.isfinite(arkaplan_guc) and arkaplan_guc >= ESIK_IZ_VAR)
        if not (iz_var and np.isfinite(yuz_farki)):
            neden = (
                "yüz kutusu yok ya da bölgeler çok küçük"
                if not np.isfinite(yuz_farki)
                else f"arka planda CFA izi yok (güç {arkaplan_guc:.4f} < {ESIK_IZ_VAR:.3f})"
            )
            olcumler.update(
                {
                    "cfa_yuz_gucu": yuz_guc,
                    "cfa_arkaplan_gucu": arkaplan_guc,
                    "cfa_yuz_arkaplan_farki": yuz_farki,
                    "iz_var": 0.0,
                }
            )
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[
                    f"Sensör izi karşılaştırması yapılamadı: {neden}. "
                    f"Kadrajın küresel CFA gücü {kuresel['cfa_gucu']:.4f}. "
                    "İzin yokluğu tek başına kanıt sayılmaz (yeniden boyutlandırma, "
                    "ağır JPEG ve ekran görüntüsü de aynı sonucu verir)."
                ],
                metrics=olcumler,
                attack_hint=SALDIRI_DEEPFAKE,
            )

        # --- skor: yalnızca yüz/arka plan farkı -------------------------------
        skor_yuz = sigmoid_esik(yuz_farki, ESIK_YUZ_FARKI, KESKINLIK_YUZ_FARKI)
        skor = float(skor_yuz)

        # --- güven ------------------------------------------------------------
        notlar: list[str] = []
        guven = GUVEN_TABAN
        guven *= float(np.clip(min(H, W) / IYI_KENAR, 0.35, 1.0))
        gorulebilir = float(kuresel["kalinti_std"])
        if not np.isfinite(gorulebilir) or gorulebilir < GORULEBILIR_KALINTI_STD:
            # "İz yok" ile "izi göremedik" ayrımı: doku yoksa yokluk kanıt değildir.
            guven *= float(np.clip(gorulebilir / GORULEBILIR_KALINTI_STD, 0.15, 1.0))
            notlar.append(
                f"ince doku zayıf (kalıntı std {gorulebilir:.2f} < {GORULEBILIR_KALINTI_STD})"
                " — CFA izi varsa bile ölçülemez"
            )
        if ctx.video_mu or str(ctx.meta.get("tur", "")) == "video":
            guven *= GUVEN_VIDEO_CARPANI
            notlar.append("video kodeği CFA izini büyük ölçüde siliyor")
        # Karşılaştırmanın gücü arka plandaki izin gücüyle sınırlıdır: iz ne
        # kadar zayıfsa fark ölçümü o kadar gürültülüdür.
        guven *= float(np.clip(arkaplan_guc / (4.0 * ESIK_IZ_VAR), 0.35, 1.0))
        guven = float(np.clip(guven, 0.0, 1.0))

        # --- kanıt ------------------------------------------------------------
        kanit: list[str] = [
            f"Kamera sensörü (CFA) izi arka planda mevcut: çapraz grup kontrastı "
            f"{kuresel['cfa_kontrast']:.3f}, faz tutarlılığı "
            f"%{kuresel['cfa_faz_tutarliligi'] * 100:.0f}; arka plan gücü "
            f"{arkaplan_guc:.3f} — karşılaştırma anlamlı."
        ]
        kanit.append(
            f"Yüz bölgesi CFA gücü {yuz_guc:.4f}, arka plan {arkaplan_guc:.4f} "
            f"(bağıl fark {yuz_farki:.2f}, eşik {ESIK_YUZ_FARKI:.2f}): "
            + (
                "aynı kadrajın iki bölgesi farklı sensör geçmişi taşıyor — "
                "yüz bu kameradan gelmiyor."
                if skor_yuz >= 0.5
                else "iki bölge aynı sensör geçmişini paylaşıyor."
            )
        )
        if notlar:
            kanit.append("Ölçüm koşulu: " + ", ".join(notlar) + "; güven düşürüldü.")

        olcumler.update(
            {
                "cfa_yuz_gucu": yuz_guc,
                "cfa_arkaplan_gucu": arkaplan_guc,
                "cfa_yuz_arkaplan_farki": yuz_farki,
                "iz_var": 1.0,
                "skor_yuz_farki": float(skor_yuz),
            }
        )

        return ChannelResult(
            name=self.name,
            attack_score=float(np.clip(skor, 0.0, 1.0)),
            confidence=guven,
            evidence=kanit[:3],
            metrics=olcumler,
            heatmap=self._isi_haritasi(bgr, float(np.clip(skor, 0.0, 1.0))),
            attack_hint=SALDIRI_DEEPFAKE,
        )

    @staticmethod
    def _isi_haritasi(bgr: np.ndarray, skor: float) -> np.ndarray | None:
        """
        Blok bazlı CFA gücünün TERSİ: izin kaybolduğu bölgeler sıcak görünür.

        Ferrara vd. 2012'nin sahtecilik haritası fikri: kadrajın CFA izi taşıyan
        bölgeleri soğuk, taşımayan bölgeleri sıcaktır. Yüz değiştirilmiş bir
        kadrajda ısı doğrudan yüzün üstüne oturur.
        """
        H, W = bgr.shape[:2]
        yesil = bgr[:, :, 1].astype(np.float32) if bgr.ndim == 3 else bgr.astype(np.float32)
        tahmin = cv2.filter2D(yesil, cv2.CV_32F, TAHMIN_CEKIRDEGI, borderType=cv2.BORDER_REFLECT)
        e2 = ((yesil - tahmin) ** 2).astype(np.float64)
        enerjiler = faz_enerjileri(e2)
        if enerjiler.shape[1] < 2 or enerjiler.shape[2] < 2:
            return None
        grup_a = 0.5 * (enerjiler[0] + enerjiler[3])
        grup_b = 0.5 * (enerjiler[1] + enerjiler[2])
        toplam = grup_a + grup_b
        yerel = np.abs(grup_a - grup_b) / np.maximum(toplam, 1e-12)
        yerel[toplam <= MIN_BLOK_ENERJI] = np.nan

        gecerli = yerel[np.isfinite(yerel)]
        if gecerli.size < MIN_BLOK_SAYISI:
            return None
        # Referans: kadrajın en güçlü CFA izi. Ona göre EKSİK olan bölge sıcak.
        referans = float(np.percentile(gecerli, 85.0))
        if referans < 1e-6:
            return None
        eksiklik = np.clip(1.0 - np.nan_to_num(yerel, nan=referans) / referans, 0.0, 1.0)

        harita = cv2.resize(eksiklik.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        harita = cv2.GaussianBlur(harita, (0, 0), sigmaX=max(2.0, BLOK * 0.75))
        harita *= ISI_TABAN + (1.0 - ISI_TABAN) * float(np.clip(skor, 0.0, 1.0))
        return np.clip(harita, 0.0, 1.0).astype(np.float32)
