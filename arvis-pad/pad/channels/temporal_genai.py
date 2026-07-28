"""
Zamansal üretim tutarsızlığı kanalı (video) — kare kare yeniden üretilen yüz.

Saldırının yapısı
-----------------
Video deepfake'leri neredeyse her zaman **kare kare** üretilir: her karede
yüz bölgesi bağımsız olarak sentezlenip kadraja harmanlanır. Zamansal
tutarlılık, üreticinin optimize ettiği bir hedef değildir; olsa bile ancak
yaklaşık sağlanır.

Buna karşılık gerçek bir videoda yüz bölgesinin **gürültü istatistiği
duraylıdır** (stationary): sensörün okuma gürültüsü ve foton gürültüsü kareden
kareye bağımsız örneklenir ama AYNI dağılımdan gelir. Yani gürültünün kendisi
değişir, gürültünün İSTATİSTİĞİ değişmez.

Kare kare üretimde ise her karede farklı bir çözüm örneklenir; yüz bölgesinin
yüksek frekans enerjisi ve dağılım şekli kareden kareye **oynar**. Gözle
"titreme/kaynama" (flicker/boiling) olarak görünen şeyin ölçülebilir hâli budur.

Ölçümün kilit fikri: ORAN SERİSİ ve ZAMANSAL RENK
-------------------------------------------------
Video kodeği (H.264/H.265) yüksek frekansı kırpar, bit hızı sahne boyunca
değişir, otomatik pozlama parlaklığı kaydırır. Bu etkilerin hepsi kadrajın
TAMAMINI birlikte etkiler. Bu yüzden ölçümü tek bir seri üzerine kurarız:

    O(t) = E_yüz(t) / E_arkaplan(t) ,      E = ortalama(R_t²)

Kodek, pozlama ve aydınlatma pay ve paydada AYNI KAREDE birlikte hareket eder
ve sadeleşir. (İlk tasarımda CV_t(E_yüz)/CV_t(E_arkaplan) kullanılıyordu; bu
ölçüldü ve terk edildi — toplu oranlama, kamera hareketinin ürettiği içerik
değişimini bastırmıyor ve gerçek ile sahte kümeleri 1.00 ile 1.04'te
tamamen örtüşüyordu. Kare-kare oranlama bunu çözer.)

Üç gösterge ölçülür; ağırlıkları ÖLÇÜLEN ayrım gücüne göre verilmiştir:

1. **Dağılım kararsızlığı (ana kanıt, ağırlık 0.50).** Her karede kalıntının
   basıklığı K_t hesaplanır. Gerçek videoda K_t neredeyse sabittir — gürültü
   hep aynı dağılımdan gelir, sahne değişse bile DAĞILIM ŞEKLİ değişmez.
   Kare kare üretimde ise her karede farklı bir doku çözümü örneklenir ve K_t
   oynar. Ölçüm std_t(K_yüz) / max(std_t(K_arkaplan), taban). Kalibrasyonda
   gerçek 0.13-0.59, sahte 4.52-8.23 verdi: bir büyüklük mertebesi boşluk.

2. **Zamansal renk (ağırlık 0.30).** Oynaklığın KENDİSİ değil, ZAMANDAKİ
   DÜZGÜNLÜĞÜ ayırt edicidir. Baş hareketi, odak kayması ve aydınlatma
   değişimi SÜREKLİ süreçlerdir: O(t) yavaş değişir, ardışık kareler
   korelasyon gösterir (gecikme-1 özilinti ρ₁). Kare kare yeniden üretim her
   karede BAĞIMSIZ örnekleme yapar; O(t) beyaz gürültüye yaklaşır, ρ₁ düşer.
   Yani: **gerçek video oynayabilir ama DÜZGÜN oynar; üretim titrer.**
   Skorda kullanılan büyüklük 1 − ρ₁'dir. Ölçümde kümeler 0.65'te değdiği
   için ana kanıt değil, destekleyicidir.

3. **Oynaklık (ağırlık 0.20).** CV_t(O) = std/ortalama. Yüz, arka plana
   kıyasla fazladan oynuyor mu? Ölçümde hızlı kamera hareketi bu değeri
   sahtelerin üstüne çıkardı; bu yüzden en düşük ağırlıktadır ve hareket
   kapısı böyle karelerde güveni ayrıca düşürür.

`zamansal` kanalından farkı (tekrar yok)
----------------------------------------
`temporal.py` HAREKETİN GEOMETRİSİNİ ölçer: optik akış, homografi iç-nokta
oranı, yeniden-izdüşüm artığı — yani "sahne düzlemsel mi" sorusu; ayrıca
parlaklık serisinin 5 Hz üstü bandına bakarak ekran yenileme vurusunu arar.
Bu kanal hiçbirini yeniden hesaplamaz: ne akış, ne homografi, ne parlaklık.
Ölçtüğü şey KALINTI İSTATİSTİĞİNİN zaman içindeki duraylılığıdır ve ölçüm
yüz ile arka plan arasında oranlanır. `temporal.py` replay'i (fiziksel ekran)
yakalar, bu kanal sentezi (kare kare üretim) yakalar.

DÜRÜSTLÜK NOTU
--------------
Hızlı baş hareketi, odak arayan otofokus ve sahne kesmeleri yüz bölgesinin
kalıntı enerjisini gerçekten oynatır. Bunlar ölçülür ve tespit edildiğinde
güven düşürülür; ancak tamamen elenemezler. Kanal, kısa ya da hareketli
videolarda bilinçli olarak kanıt üretmemeyi tercih eder.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..dsp import basiklik, degisim_katsayisi, yuksek_gecirgen
from ..io_utils import gri, sigmoid_esik
from ..types import SALDIRI_DEEPFAKE, AnalysisContext, ChannelResult

# --- örnekleme / kapsam ----------------------------------------------------
MIN_KARE = 12  # bunun altında zaman serisi istatistiği anlamsız
MAKS_KARE = 48  # hız tavanı; 48 kare 1.5-2 sn'lik bir pencere demektir
KALINTI_SIGMA = 1.0
YUZ_PAYI = 0.10
ARKAPLAN_PAYI = 0.45  # yüz kutusu bu oranda genişletilip arka plandan ÇIKARILIR
MIN_BOLGE_PIKSEL = 1500

MIN_FPS = 8.0
# Basıklık oranının paydası için mutlak taban: çok duraylı bir arka planda
# std_t(K) sıfıra gider ve oran patlar. 8 bit kalıntının basıklık ölçüm
# gürültüsünün gerçekçi alt sınırı.
BASIKLIK_PAYDA_TABANI = 0.05

# ---------------------------------------------------------------------------
# EŞİKLER — tools/kalibre_deepfake.py ile ölçüldü
# ---------------------------------------------------------------------------
# (1) basiklik_kararsizligi = std_t(K_yüz) / max(std_t(K_arkaplan), taban)
#     ÖLÇÜLEN ARALIK (en güçlü ayraç — bir büyüklük mertebesi boşluk):
#       NEGATİF: gerçek (s9) 0.13 | gerçek 0.33 | durağan 0.36 |
#         hızlı hareket 0.59
#       POZİTİF: deepfake (s9) 4.52 | deepfake hafif 4.72 | deepfake 8.23
#     Eşik 2.00 iki kümenin tam ortasında (0.59 ile 4.52 arası).
ESIK_BASIKLIK = 2.00
KESKINLIK_BASIKLIK = 1.20

# (2) oran_beyazligi = 1 − ρ₁(O)  — zamansal renk
#     ÖLÇÜLEN ARALIK: NEGATİF hızlı hareket 0.08 | gerçek 0.41 |
#       gerçek (s9) 0.64 | durağan 0.65  ||  POZİTİF deepfake hafif 0.65 |
#       deepfake 0.77 | deepfake (s9) 1.28
#     Kümeler 0.65'te DEĞİYOR: ayrım zayıf, bu yüzden ağırlığı ikinci sırada.
#     Durağan sahnenin 0.65'i gürültüden gelir; oynaklık kapısı onu bastırır.
ESIK_BEYAZLIK = 0.70
KESKINLIK_BEYAZLIK = 6.0

# (3) oran_oynakligi = CV_t(O), O(t) = E_yüz(t)/E_arkaplan(t)
#     ÖLÇÜLEN ARALIK: NEGATİF durağan 0.005 | gerçek 0.050 | gerçek (s9) 0.056
#       | hızlı hareket 0.154  ||  POZİTİF hafif 0.089 | (s9) 0.112 | 0.121
#     Hızlı hareket (0.154) pozitiflerin üstüne çıkıyor: bu terim tek başına
#     hareketi saldırıdan ayıramaz. Bu yüzden en düşük ağırlıktadır VE hareket
#     kapısı (HAREKET_ESIK) böyle karelerde güveni ayrıca düşürür.
ESIK_OYNAKLIK = 0.09
KESKINLIK_OYNAKLIK = 30.0

# --- füzyon ----------------------------------------------------------------
# Ağırlıklar ölçülen ayrım gücüne göre: basıklık kararsızlığı iki kümeyi tek
# başına ayırıyor; zamansal renk ve oynaklık destekleyici.
AGIRLIK_BASIKLIK = 0.50
AGIRLIK_BEYAZLIK = 0.30
AGIRLIK_OYNAKLIK = 0.20

# --- güven -----------------------------------------------------------------
GUVEN_TABAN = 0.90
IYI_KARE_SAYISI = 30.0
MIN_YUZ_KENAR = 64.0
IYI_YUZ_KENAR = 160.0
# Hareket kapısı: arka plandaki ardışık kare farkının ortalaması bu değerin
# üstündeyse kamera/sahne hızla değişiyordur ve yüz kutusu artık yüzü doğru
# takip etmiyordur (kutu ilk karede bir kez bulunur).
HAREKET_ESIK = 12.0
HAREKET_CARPANI = 0.40


def _dikdortgen(bbox: tuple[int, int, int, int], pay: float, H: int, W: int) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    dx, dy = int(w * pay), int(h * pay)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(W, x + w + dx), min(H, y + h + dy)
    return x0, y0, x1, y1


def _egilimsiz(seri: np.ndarray) -> np.ndarray:
    """Doğrusal eğilimi (yavaş sürüklenme) çıkarılmış seri."""
    n = seri.size
    t = np.arange(n, dtype=np.float64)
    return seri - np.polyval(np.polyfit(t, seri, 1), t)


def _lag1_ozilinti(seri: np.ndarray) -> float:
    """
    Gecikme-1 özilinti ρ₁ — serinin "zamansal rengi".

    Sürekli fiziksel bir süreç (hareket, aydınlatma) ρ₁ ≈ 0.7-0.95 verir;
    kareden kareye bağımsız örnekleme (kare kare üretim) ρ₁ ≈ 0 verir.
    Bu, oynaklığın BÜYÜKLÜĞÜNDEN bağımsız bir ölçüdür: bir sahne çok
    oynayabilir ama düzgün oynuyorsa gerçektir.
    """
    if seri.size < 6:
        return float("nan")
    x = _egilimsiz(seri)
    if float(x.std()) < 1e-12:
        return float("nan")
    onceki, sonraki = x[:-1], x[1:]
    if float(onceki.std()) < 1e-12 or float(sonraki.std()) < 1e-12:
        return float("nan")
    return float(np.corrcoef(onceki, sonraki)[0, 1])


def zamansal_genai_olcumleri(ctx: AnalysisContext) -> dict[str, float]:
    """
    Yüz ve arka plan kalıntı serilerinden zamansal göstergeleri çıkarır.

    Saf ölçüm: eşik/skor yok. `tools/kalibre_deepfake.py` bunu çağırır.
    """
    kareler = ctx.frames[:MAKS_KARE]
    n = len(kareler)
    bbox = ctx.primary.face_bbox
    H, W = ctx.primary.bgr.shape[:2]

    bos = {
        "kare_sayisi": float(n),
        "oran_beyazligi": float("nan"),
        "oran_ozilinti": float("nan"),
        "oran_oynakligi": float("nan"),
        "basiklik_kararsizligi": float("nan"),
        "yuz_cv": float("nan"),
        "arkaplan_cv": float("nan"),
        "hareket_ort": float("nan"),
        "yuz_piksel": 0.0,
        "arkaplan_piksel": 0.0,
    }
    if n < MIN_KARE or bbox is None:
        return bos

    fx0, fy0, fx1, fy1 = _dikdortgen(bbox, YUZ_PAYI, H, W)
    yuz_piksel = (fx1 - fx0) * (fy1 - fy0)

    # Arka plan bölgesi: yüz kutusu payla genişletilip kadrajdan ÇIKARILIR.
    # Selfie/portre kadrajında yüz kareyi doldurabilir ve varsayılan pay hiç
    # arka plan bırakmaz. Bu durumda payı kademeli daraltırız; hiçbiri
    # yetmezse ölçüm yapılmaz (uydurma bir arka plan seçmeyiz).
    arkaplan_maske = None
    arkaplan_piksel = 0
    for pay in (ARKAPLAN_PAYI, 0.25, 0.10, 0.0):
        ax0, ay0, ax1, ay1 = _dikdortgen(bbox, pay, H, W)
        aday = np.ones((H, W), dtype=bool)
        aday[ay0:ay1, ax0:ax1] = False
        adet = int(np.count_nonzero(aday))
        if adet >= MIN_BOLGE_PIKSEL:
            arkaplan_maske, arkaplan_piksel = aday, adet
            break
    bos["yuz_piksel"] = float(yuz_piksel)
    bos["arkaplan_piksel"] = float(arkaplan_piksel)
    if yuz_piksel < MIN_BOLGE_PIKSEL or arkaplan_maske is None:
        return bos

    yuz_e: list[float] = []
    arka_e: list[float] = []
    yuz_k: list[float] = []
    arka_k: list[float] = []
    hareket: list[float] = []
    onceki_arka: np.ndarray | None = None

    for kare in kareler:
        g = gri(kare.bgr).astype(np.float32) if kare.bgr.ndim == 3 else kare.bgr.astype(np.float32)
        if g.shape[:2] != (H, W):  # değişken çözünürlük: kareyi atla
            continue
        r = yuksek_gecirgen(g, KALINTI_SIGMA)
        yuz_r = r[fy0:fy1, fx0:fx1]
        arka_r = r[arkaplan_maske]
        yuz_e.append(float(np.mean(yuz_r**2)))
        arka_e.append(float(np.mean(arka_r**2)))
        yuz_k.append(basiklik(yuz_r))
        arka_k.append(basiklik(arka_r))
        arka_g = g[arkaplan_maske]
        if onceki_arka is not None:
            hareket.append(float(np.mean(np.abs(arka_g - onceki_arka))))
        onceki_arka = arka_g

    if len(yuz_e) < MIN_KARE:
        return bos

    yuz_dizi = np.asarray(yuz_e, dtype=np.float64)
    arka_dizi = np.asarray(arka_e, dtype=np.float64)

    # ORAN SERİSİ: kodek, pozlama ve aydınlatma AYNI KAREDE sadeleşir.
    oran = yuz_dizi / np.maximum(arka_dizi, 1e-9)
    oran_cv = degisim_katsayisi(oran)
    ozilinti = _lag1_ozilinti(oran)
    beyazlik = float(1.0 - ozilinti) if np.isfinite(ozilinti) else float("nan")

    yuz_k_dizi = np.asarray([v for v in yuz_k if np.isfinite(v)], dtype=np.float64)
    arka_k_dizi = np.asarray([v for v in arka_k if np.isfinite(v)], dtype=np.float64)
    if yuz_k_dizi.size >= MIN_KARE and arka_k_dizi.size >= MIN_KARE:
        payda = max(float(arka_k_dizi.std()), BASIKLIK_PAYDA_TABANI)
        basiklik_orani = float(yuz_k_dizi.std() / payda)
    else:
        basiklik_orani = float("nan")

    return {
        "kare_sayisi": float(len(yuz_e)),
        "oran_beyazligi": beyazlik,
        "oran_ozilinti": float(ozilinti),
        "oran_oynakligi": float(oran_cv),
        "basiklik_kararsizligi": basiklik_orani,
        "yuz_cv": float(degisim_katsayisi(yuz_dizi)),
        "arkaplan_cv": float(degisim_katsayisi(arka_dizi)),
        "yuz_enerji_ort": float(yuz_dizi.mean()),
        "arkaplan_enerji_ort": float(arka_dizi.mean()),
        "hareket_ort": float(np.mean(hareket)) if hareket else float("nan"),
        "yuz_piksel": float(yuz_piksel),
        "arkaplan_piksel": float(arkaplan_piksel),
    }


@kanal_kaydet
class TemporalGenAiChannel(BaseChannel):
    """Yüz bölgesinin kalıntı istatistiğinin zaman içindeki duraylılığını ölçer."""

    name = "zamansal_genai"
    requires_video = True
    default_weight = 1.3
    aciklama = (
        "Yüz ve arka plan kalıntı enerjisinin zaman serilerini karşılaştırarak "
        "kare kare yeniden üretimin bıraktığı titreme/kararsızlık izini arar."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        if kare.face_bbox is None:
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                attack_hint=SALDIRI_DEEPFAKE,
                error="yüz bulunamadı; yüz/arka plan oranı kurulamadı",
                metrics={"kare_sayisi": float(len(ctx.frames))},
            )

        olcumler = zamansal_genai_olcumleri(ctx)
        n = int(olcumler["kare_sayisi"])
        if n < MIN_KARE:
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[
                    f"Yalnızca {n} kullanılabilir kare (asgari {MIN_KARE}); "
                    "zamansal istatistik kurulamadı."
                ],
                metrics=olcumler,
                attack_hint=SALDIRI_DEEPFAKE,
            )
        if not np.isfinite(olcumler["oran_oynakligi"]):
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[
                    "Yüz ya da arka plan bölgesi ölçüm için çok küçük "
                    f"(yüz {int(olcumler['yuz_piksel'])} px, "
                    f"arka plan {int(olcumler['arkaplan_piksel'])} px)."
                ],
                metrics=olcumler,
                attack_hint=SALDIRI_DEEPFAKE,
            )

        # --- alt skorlar ------------------------------------------------------
        skor_beyazlik = (
            sigmoid_esik(olcumler["oran_beyazligi"], ESIK_BEYAZLIK, KESKINLIK_BEYAZLIK)
            if np.isfinite(olcumler["oran_beyazligi"])
            else float("nan")
        )
        skor_oynaklik = sigmoid_esik(olcumler["oran_oynakligi"], ESIK_OYNAKLIK, KESKINLIK_OYNAKLIK)
        skor_basiklik = (
            sigmoid_esik(olcumler["basiklik_kararsizligi"], ESIK_BASIKLIK, KESKINLIK_BASIKLIK)
            if np.isfinite(olcumler["basiklik_kararsizligi"])
            else float("nan")
        )

        # Zamansal renk yalnızca ORTADA ÖLÇÜLECEK BİR OYNAKLIK VARSA anlamlıdır:
        # tamamen durağan bir oran serisinde ρ₁ gürültüden hesaplanır ve
        # rastgele düşük çıkabilir. Oynaklık kapısı bunu engeller.
        if np.isfinite(skor_beyazlik):
            skor_beyazlik *= float(np.clip(olcumler["oran_oynakligi"] / ESIK_OYNAKLIK, 0.0, 1.0))

        cift = [
            (skor_beyazlik, AGIRLIK_BEYAZLIK),
            (skor_oynaklik, AGIRLIK_OYNAKLIK),
            (skor_basiklik, AGIRLIK_BASIKLIK),
        ]
        gecerli = [(s, a) for s, a in cift if np.isfinite(s)]
        toplam_agirlik = sum(a for _s, a in gecerli)
        skor = float(sum(s * a for s, a in gecerli) / toplam_agirlik) if toplam_agirlik > 0 else 0.0

        # --- güven ------------------------------------------------------------
        notlar: list[str] = []
        guven = GUVEN_TABAN
        guven *= float(np.clip(n / IYI_KARE_SAYISI, 0.35, 1.0))
        if n < IYI_KARE_SAYISI:
            notlar.append(f"{n} kare (ideal ≥{IYI_KARE_SAYISI:.0f})")
        yuz_kenar = float(min(kare.face_bbox[2], kare.face_bbox[3]))
        guven *= float(
            np.clip((yuz_kenar - MIN_YUZ_KENAR) / (IYI_YUZ_KENAR - MIN_YUZ_KENAR), 0.30, 1.0)
        )
        guven *= float(np.clip(toplam_agirlik, 0.4, 1.0))
        if ctx.fps < MIN_FPS:
            notlar.append(f"fps bilinmiyor/düşük ({ctx.fps:.0f}); titreme bandı ölçülemedi")
        hareket = olcumler["hareket_ort"]
        if np.isfinite(hareket) and hareket > HAREKET_ESIK:
            # Yüz kutusu ilk karede bir kez bulunur; sahne hızla değişiyorsa
            # kutu artık yüzü göstermiyordur ve seri kirlenir.
            guven *= HAREKET_CARPANI
            notlar.append(f"sahne hareketli (kare farkı {hareket:.1f}); yüz kutusu kayabilir")
        guven = float(np.clip(guven, 0.0, 1.0))

        # --- kanıt ------------------------------------------------------------
        kanit: list[str] = []
        if np.isfinite(skor_beyazlik) and skor_beyazlik >= 0.5:
            kanit.append(
                f"Yüz/arka plan kalıntı enerjisi oranı zamanda BEYAZ: gecikme-1 özilinti "
                f"ρ₁={olcumler['oran_ozilinti']:.2f} (sürekli fiziksel hareket 0.7-0.95 verir). "
                f"Oran %{olcumler['oran_oynakligi'] * 100:.1f} oynuyor ama düzgün değil — "
                "her kare bağımsız üretilmiş."
            )
        elif np.isfinite(olcumler["oran_ozilinti"]):
            kanit.append(
                f"Yüz/arka plan enerji oranı zamanda düzgün: ρ₁="
                f"{olcumler['oran_ozilinti']:.2f}, oynaklık %"
                f"{olcumler['oran_oynakligi'] * 100:.1f} (eşik %{ESIK_OYNAKLIK * 100:.0f}) — "
                "değişim sürekli bir süreçten geliyor, titreme yok."
            )
        if skor_oynaklik >= 0.5:
            kanit.append(
                f"Yüz bölgesi arka plana kıyasla fazladan oynuyor: oran serisinin değişim "
                f"katsayısı %{olcumler['oran_oynakligi'] * 100:.1f} "
                f"(yüz CV %{olcumler['yuz_cv'] * 100:.1f} / arka plan CV "
                f"%{olcumler['arkaplan_cv'] * 100:.1f})."
            )
        if np.isfinite(skor_basiklik) and skor_basiklik >= 0.5:
            kanit.append(
                f"Kalıntı dağılımının basıklığı yüzde {olcumler['basiklik_kararsizligi']:.1f} kat "
                "daha kararsız: her karede farklı bir doku çözümü üretilmiş."
            )
        elif notlar:
            kanit.append("Ölçüm koşulu: " + ", ".join(notlar) + "; güven düşürüldü.")

        olcumler.update(
            {
                "skor_beyazlik": float(skor_beyazlik),
                "skor_oynaklik": float(skor_oynaklik),
                "skor_basiklik": float(skor_basiklik),
                "fps": float(ctx.fps),
            }
        )

        return ChannelResult(
            name=self.name,
            attack_score=skor,
            confidence=guven,
            evidence=kanit[:3],
            metrics=olcumler,
            heatmap=self._isi_haritasi(ctx, skor),
            attack_hint=SALDIRI_DEEPFAKE,
        )

    @staticmethod
    def _isi_haritasi(ctx: AnalysisContext, skor: float) -> np.ndarray | None:
        """
        Piksel bazlı zamansal kalıntı oynaklığı.

        Her piksel için kalıntı enerjisinin zaman içindeki std/ortalama değeri
        hesaplanır: kare kare yeniden üretilen bölgeler (yüz) sıcak, duraylı
        sensör gürültüsü taşıyan bölgeler (arka plan) soğuk çıkar. Böylece
        "video sahte" demekle kalmayıp KADRAJIN NERESİNİN sahte olduğu gösterilir.
        """
        kareler = ctx.frames[:MAKS_KARE]
        if len(kareler) < MIN_KARE:
            return None
        H, W = ctx.primary.bgr.shape[:2]
        # Bellek için 12 kareye seyrelt; oynaklık ölçüsü için yeterli.
        secilen = kareler[:: max(1, len(kareler) // 12)][:12]
        yigin: list[np.ndarray] = []
        for kare in secilen:
            if kare.bgr.shape[:2] != (H, W):
                continue
            g = gri(kare.bgr).astype(np.float32) if kare.bgr.ndim == 3 else kare.bgr.astype(np.float32)
            e = yuksek_gecirgen(g, KALINTI_SIGMA) ** 2
            yigin.append(cv2.boxFilter(e, cv2.CV_32F, (15, 15), normalize=True))
        if len(yigin) < 4:
            return None
        dizi = np.stack(yigin, axis=0)
        ort = dizi.mean(axis=0)
        cv_harita = dizi.std(axis=0) / np.maximum(ort, 1e-4)
        cv_harita = cv2.GaussianBlur(cv_harita, (0, 0), max(3.0, min(H, W) * 0.01))
        ust = float(np.percentile(cv_harita, 98.0))
        if ust < 1e-9:
            return None
        harita = np.clip(cv_harita / ust, 0.0, 1.0)
        harita *= 0.30 + 0.70 * float(np.clip(skor, 0.0, 1.0))
        return np.clip(harita, 0.0, 1.0).astype(np.float32)
