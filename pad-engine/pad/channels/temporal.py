"""
Zamansal tutarlılık kanalı — optik akış, düzlemsel hareket (homografi) ve
ekran titremesi.

Fiziksel/matematiksel gerekçe
-----------------------------
1) DÜZLEMSELLİK. Tablet/telefon/monitör ekranından yeniden oynatılan (replay)
   ya da basılı bir posterden alınan görüntüde kamera tek bir DÜZLEMİ görür.
   Düzlemsel bir sahnenin iki görüntüsü arasındaki eşleme tam olarak bir
   homografi ile açıklanır (Hartley & Zisserman, *Multiple View Geometry*,
   böl. 13 "plane induced homography": x' = H x). Bu yüzden kamera veya
   saldırganın eli sallansa bile RANSAC ile bulunan homografinin iç-nokta
   (inlier) oranı ~1'e yaklaşır ve yeniden-izdüşüm artığı alt-piksel seviyede
   kalır.
   Gerçek 3B bir yüzte baş dönerken burun ucu, yanak ve arka plan farklı
   derinliklerde olduğundan HAREKET PARALAKSI doğar: d = f * B * (1/Z1 - 1/Z2).
   Tek bir homografi sahneyi açıklayamaz; artık büyür, iç-nokta oranı düşer.
   Bu ayrım klasik PAD literatüründe kullanılmıştır (Wang vd., "Face liveness
   detection using 3D structure recovered from a single camera", ICB 2013;
   de Freitas Pereira vd., "Can face anti-spoofing countermeasures work in a
   real world scenario?", ICB 2013).

2) TİTREME (flicker). LCD/OLED panelin yenileme frekansı ile kameranın poz
   süresi senkron olmadığından, kaydedilen karelerin ortalama parlaklığında
   yüksek frekanslı bir vuru (beat) belirir. Canlı sahnede aydınlatma
   değişimi neredeyse tamamen düşük frekanslıdır (baş/gövde hareketi, < 3 Hz).
   Yüz bölgesi ortalama parlaklığının zaman serisine rFFT uygulanıp 5 Hz üstü
   bant enerji payı ölçülür.

Kanal, bu iki bağımsız kanıtı ağırlıklı sigmoid ortalamasıyla birleştirir.
Hareket yoksa düzlemsellik testi matematiksel olarak anlamsızdır (her şey
homografiye uyar) — bu durumda skor değil GÜVEN düşürülür.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, normalize01, sigmoid_esik
from ..types import SALDIRI_EKRAN_REPLAY, AnalysisContext, ChannelResult

# --- çalışma ölçeği / performans -------------------------------------------
# Takip 480 px uzun kenarda yapılır: piksel eşiklerinin (artık, akış) çözünürlükten
# bağımsız olmasını sağlar ve 60 karelik videoyu ~1-2 sn'de bitirir.
CALISMA_UZUN_KENAR = 480
MAKS_CIFT = 40  # en fazla bu kadar ardışık kare çifti işlenir (hız sınırı)
MAKS_NOKTA = 200  # goodFeaturesToTrack üst sınırı
HEDEF_NOKTA = 20  # homografinin sağlam olması için hedeflenen nokta sayısı
MIN_NOKTA_CIFT = 12  # bir çiftin geçerli sayılması için gereken asgari eşleşme
ROI_PAY = 0.6  # yüz kutusu bu oranda genişletilir: yüz + çevre (paralaks arka planda güçlü)
FLICKER_PAY = 0.15  # parlaklık serisi için yüz kutusu payı

# --- takip kalitesi ---------------------------------------------------------
# İleri-geri (forward-backward) takip hatası eşiği. Kalman/LK literatüründe
# standart FB kontrolü (Kalal vd., "Forward-Backward Error", ICPR 2010).
# Gürültülü/uydurma karelerde eşleşmeler bu testi geçemez -> güven düşer.
FB_ESIK_PX = 1.0
LK_PARAM = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
)

# --- homografi --------------------------------------------------------------
# RANSAC iç-nokta eşiği: 480 px ölçekte 1.2 piksel. Gerçek bir yüzün paralaksı
# tipik olarak 1-4 px olduğundan bu eşik düzlemsel/3B ayrımını korur; klasik
# 3.0 px değeri 3B yüzü de "düzlemsel" göstermeye başlar.
RANSAC_ESIK_PX = 1.2
ARTIK_KIRP_PX = 5.0  # ısı haritası ve medyan için artık üst sınırı (aykırı değer koruması)

# Replay'de iç-nokta oranı pratikte 0.90-1.00; gerçek 3B yüzte 0.55-0.80 aralığında
# ölçülür. Eşik 0.82 ikisinin arasına konumlandırılmıştır.
IC_ORAN_ESIK = 0.82
IC_ORAN_KESKINLIK = 14.0

# Yeniden-izdüşüm artığı: düzlemsel sahnede alt-piksel (< 0.3 px), 3B yüzte
# 0.8-2.5 px. Eşik 0.60 px. NEGATİF keskinlik: ölçüm KÜÇÜLDÜKÇE skor artar.
ARTIK_ESIK_PX = 0.60
ARTIK_KESKINLIK = -6.0

# --- titreme ----------------------------------------------------------------
FLICKER_ALT_HZ = 5.0  # bu frekansın üstü "ekran vurusu" bandı sayılır
MIN_FPS_FLICKER = 12.0  # Nyquist: 5 Hz bandını görebilmek için fps > 10 olmalı
MIN_KARE_FLICKER = 12  # spektrumun anlamlı olması için asgari örnek sayısı
# Canlı sahnede >5 Hz enerji payı genelde < 0.20 (sadece sensör gürültüsü);
# ekran replay'inde vuru bileşeni payı 0.4+ seviyesine çıkar.
TITREME_ESIK = 0.35
TITREME_KESKINLIK = 10.0

# --- karar/güven ------------------------------------------------------------
MIN_KARE = 8  # bunun altında zamansal analiz yapılmaz (güven 0)
# 480 px ölçekte kare başına ortalama akış bu değerin altındaysa sahne
# neredeyse durağandır: her şey homografiye uyar, test ayırt edici değildir.
HAREKET_ESIK_PX = 0.35
HAREKETSIZ_GUVEN = 0.3
YON_MIN_BUYUKLUK_PX = 0.15  # yön tutarlılığı için dikkate alınacak asgari akış

AGIRLIK_IC_ORAN = 1.0
AGIRLIK_ARTIK = 1.0
AGIRLIK_TITREME = 0.6


def _calisma_gri(bgr: np.ndarray, olcek: float) -> np.ndarray:
    """Kareyi griye çevirip çalışma ölçeğine küçültür."""
    g = gri(bgr)
    if olcek < 1.0:
        g = cv2.resize(g, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    return g


def _roi_maskesi(sekil: tuple[int, int], bbox: tuple[int, int, int, int] | None, olcek: float) -> np.ndarray | None:
    """Yüz + çevresi için goodFeaturesToTrack maskesi (bbox yoksa None = tüm kare)."""
    if bbox is None:
        return None
    h, w = sekil
    x, y, bw, bh = (v * olcek for v in bbox)
    dx, dy = bw * ROI_PAY, bh * ROI_PAY
    x0 = int(max(0, x - dx))
    y0 = int(max(0, y - dy))
    x1 = int(min(w, x + bw + dx))
    y1 = int(min(h, y + bh + dy))
    if x1 - x0 < 40 or y1 - y0 < 40:  # kutu çok küçükse tüm kareyi kullan
        return None
    maske = np.zeros((h, w), dtype=np.uint8)
    maske[y0:y1, x0:x1] = 255
    return maske


def _kose_bul(g: np.ndarray, maske: np.ndarray | None) -> np.ndarray | None:
    """Köşe noktaları; az nokta çıkarsa kaliteyi gevşetip bir kez daha dener."""
    p = cv2.goodFeaturesToTrack(g, maxCorners=MAKS_NOKTA, qualityLevel=0.01, minDistance=5, blockSize=7, mask=maske)
    if p is None or len(p) < HEDEF_NOKTA:
        p2 = cv2.goodFeaturesToTrack(g, maxCorners=MAKS_NOKTA, qualityLevel=0.003, minDistance=3, blockSize=5, mask=maske)
        if p2 is not None and (p is None or len(p2) > len(p)):
            p = p2
    return None if p is None else p.astype(np.float32)


def _titreme_olc(ctx: AnalysisContext) -> tuple[float | None, float, float]:
    """
    Yüz bölgesi ortalama parlaklığının zaman serisinden titreme ölçümü.

    Döndürür: (5 Hz üstü enerji payı | None, ardışık fark std'si, ortalama parlaklık)
    """
    seri = np.array([float(np.mean(gri(f.yuz_kirp(FLICKER_PAY)))) for f in ctx.frames], dtype=np.float64)
    fark_std = float(np.std(np.diff(seri))) if seri.size > 1 else 0.0
    ort = float(np.mean(seri))
    n = seri.size
    if ctx.fps < MIN_FPS_FLICKER or n < MIN_KARE_FLICKER:
        return None, fark_std, ort
    # Aydınlatma sürüklenmesini (düşük frekanslı bileşen) doğrusal uydurma ile at.
    t = np.arange(n, dtype=np.float64)
    kalinti = seri - np.polyval(np.polyfit(t, seri, 1), t)
    pencere = np.hanning(n)
    spektrum = np.abs(np.fft.rfft(kalinti * pencere)) ** 2
    frekans = np.fft.rfftfreq(n, d=1.0 / float(ctx.fps))
    toplam = float(np.sum(spektrum[1:]))
    if toplam <= 1e-12:
        return 0.0, fark_std, ort
    yuksek = float(np.sum(spektrum[1:][frekans[1:] >= FLICKER_ALT_HZ]))
    return float(np.clip(yuksek / toplam, 0.0, 1.0)), fark_std, ort


@kanal_kaydet
class TemporalChannel(BaseChannel):
    """Kareler arası hareketin düzlemselliğini ve ekran titremesini ölçer."""

    name = "zamansal"
    requires_video = True
    default_weight = 1.1
    aciklama = "Optik akış + homografi artığı ile düzlemsel hareket ve ekran titremesi tespiti"

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kareler = ctx.frames
        n = len(kareler)
        birincil = ctx.primary
        yuk, gen = birincil.bgr.shape[:2]

        if n < MIN_KARE:
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[f"Yalnızca {n} kare var (asgari {MIN_KARE}); zamansal analiz yapılamadı."],
                metrics={"kare_sayisi": float(n)},
                attack_hint=SALDIRI_EKRAN_REPLAY,
            )

        olcek = min(1.0, CALISMA_UZUN_KENAR / float(max(yuk, gen)))
        griler = [_calisma_gri(f.bgr, olcek) for f in kareler]
        ch, cw = griler[0].shape[:2]
        maske = _roi_maskesi((ch, cw), birincil.face_bbox, olcek)

        # İşlenecek ardışık kare çiftleri (hız sınırı için seyreltilir).
        if n - 1 <= MAKS_CIFT:
            cift_baslari = list(range(n - 1))
        else:
            cift_baslari = sorted(set(np.linspace(0, n - 2, MAKS_CIFT).astype(int).tolist()))

        ic_oranlar: list[float] = []
        artik_medyanlar: list[float] = []
        akis_ortalamalar: list[float] = []
        yon_tutarliliklar: list[float] = []
        nokta_sayilari: list[int] = []

        agirlik_izgara = np.zeros((ch, cw), dtype=np.float32)
        artik_izgara = np.zeros((ch, cw), dtype=np.float32)

        for i in cift_baslari:
            g0, g1 = griler[i], griler[i + 1]
            p0 = _kose_bul(g0, maske)
            if p0 is None or len(p0) < MIN_NOKTA_CIFT:
                continue
            p1, durum, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **LK_PARAM)
            if p1 is None:
                continue
            p0r, durum_geri, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **LK_PARAM)
            if p0r is None:
                continue
            fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
            iyi = (durum.ravel() == 1) & (durum_geri.ravel() == 1) & np.isfinite(fb) & (fb < FB_ESIK_PX)
            a0 = p0.reshape(-1, 2)[iyi]
            a1 = p1.reshape(-1, 2)[iyi]
            if len(a0) < MIN_NOKTA_CIFT:
                continue

            akis = a1 - a0
            buyukluk = np.linalg.norm(akis, axis=1)
            akis_ortalamalar.append(float(np.mean(buyukluk)))
            hareketli = buyukluk > YON_MIN_BUYUKLUK_PX
            if int(np.count_nonzero(hareketli)) >= 5:
                birim = akis[hareketli] / buyukluk[hareketli][:, None]
                yon_tutarliliklar.append(float(np.linalg.norm(np.mean(birim, axis=0))))

            H, ic_maske = cv2.findHomography(
                a0.reshape(-1, 1, 2), a1.reshape(-1, 1, 2), cv2.RANSAC, RANSAC_ESIK_PX, maxIters=2000, confidence=0.995
            )
            if H is None or ic_maske is None:
                continue
            tahmin = cv2.perspectiveTransform(a0.reshape(-1, 1, 2), H).reshape(-1, 2)
            artik = np.linalg.norm(tahmin - a1, axis=1)
            if not np.all(np.isfinite(artik)):
                artik = np.nan_to_num(artik, nan=ARTIK_KIRP_PX, posinf=ARTIK_KIRP_PX)

            ic_oranlar.append(float(np.mean(ic_maske.ravel() == 1)))
            artik_medyanlar.append(float(np.median(np.clip(artik, 0.0, ARTIK_KIRP_PX))))
            nokta_sayilari.append(int(len(a0)))

            # Isı haritası birikimi: nokta konumlarına artık değerini serp.
            xi = np.clip(a0[:, 0].astype(np.int32), 0, cw - 1)
            yi = np.clip(a0[:, 1].astype(np.int32), 0, ch - 1)
            np.add.at(agirlik_izgara, (yi, xi), 1.0)
            np.add.at(artik_izgara, (yi, xi), np.clip(artik, 0.0, ARTIK_KIRP_PX).astype(np.float32))

        titreme, parlaklik_fark_std, parlaklik_ort = _titreme_olc(ctx)

        olcumler: dict[str, float] = {
            "kare_sayisi": float(n),
            "cift_sayisi": float(len(cift_baslari)),
            "gecerli_cift": float(len(ic_oranlar)),
            "calisma_olcegi": float(round(olcek, 4)),
            "parlaklik_fark_std": float(parlaklik_fark_std),
            "parlaklik_ort": float(parlaklik_ort),
            "titreme_orani": float(titreme) if titreme is not None else float("nan"),
        }

        if not ic_oranlar:
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[
                    f"{len(cift_baslari)} kare çiftinin hiçbirinde {MIN_NOKTA_CIFT} güvenilir eşleşme bulunamadı; "
                    "hareket modeli kurulamadı."
                ],
                metrics=olcumler,
                attack_hint=SALDIRI_EKRAN_REPLAY,
            )

        ic_oran = float(np.median(ic_oranlar))
        artik_med = float(np.median(artik_medyanlar))
        akis_ort = float(np.mean(akis_ortalamalar)) if akis_ortalamalar else 0.0
        yon_tut = float(np.median(yon_tutarliliklar)) if yon_tutarliliklar else 0.0
        nokta_med = float(np.median(nokta_sayilari))
        artik_hareket_orani = float(artik_med / max(akis_ort, 1e-3))

        # --- skor bileşenleri --------------------------------------------
        skor_ic = sigmoid_esik(ic_oran, IC_ORAN_ESIK, IC_ORAN_KESKINLIK)
        skor_artik = sigmoid_esik(artik_med, ARTIK_ESIK_PX, ARTIK_KESKINLIK)
        bilesenler: list[tuple[float, float]] = [(skor_ic, AGIRLIK_IC_ORAN), (skor_artik, AGIRLIK_ARTIK)]
        skor_titreme = float("nan")
        if titreme is not None:
            skor_titreme = sigmoid_esik(titreme, TITREME_ESIK, TITREME_KESKINLIK)
            bilesenler.append((skor_titreme, AGIRLIK_TITREME))
        toplam_agirlik = sum(w for _, w in bilesenler)
        skor = float(sum(s * w for s, w in bilesenler) / toplam_agirlik)

        # --- güven ---------------------------------------------------------
        guven = 1.0
        gecerli_oran = len(ic_oranlar) / float(len(cift_baslari))
        if gecerli_oran < 0.6:  # çiftlerin çoğunda takip tutmadıysa ölçüm kırılgandır
            guven *= max(0.3, gecerli_oran)
        if nokta_med < HEDEF_NOKTA:
            guven *= max(0.4, nokta_med / HEDEF_NOKTA)
        if birincil.face_bbox is None:
            guven *= 0.8  # yüz kutusu yok: tüm kare üzerinden ölçüldü
        elif birincil.face_bbox[2] * olcek < 80:
            guven *= 0.85  # yüz çalışma ölçeğinde çok küçük
        if min(yuk, gen) < 200:
            guven *= 0.75  # düşük çözünürlük: alt-piksel artık ölçümü gürültülü
        if titreme is None:
            guven *= 0.9  # fps/kare sayısı titreme spektrumuna yetmedi

        hareketsiz = akis_ort < HAREKET_ESIK_PX
        if hareketsiz:
            # Durağan sahnede her şey homografiye uyar; düzlemsellik testi anlamsız.
            guven = min(guven, HAREKETSIZ_GUVEN)
        guven = float(np.clip(guven, 0.0, 1.0))

        # --- kanıt ---------------------------------------------------------
        kanit = [
            f"Homografi iç-nokta oranı {ic_oran:.2f}, yeniden-izdüşüm artığı medyanı {artik_med:.2f} px "
            f"({int(nokta_med)} nokta, {len(ic_oranlar)} kare çifti).",
        ]
        if hareketsiz:
            kanit.append(
                f"Ortalama akış {akis_ort:.2f} px (< {HAREKET_ESIK_PX} px): sahne durağan, "
                "düzlemsellik testi ayırt edici değil, güven düşürüldü."
            )
        elif skor_ic > 0.6 and skor_artik > 0.6:
            kanit.append(
                f"Hareket tek düzlemle açıklanıyor (paralaks yok): {akis_ort:.2f} px akışa karşılık "
                f"{artik_med:.2f} px artık — ekran/poster düzlemi göstergesi."
            )
        else:
            kanit.append(
                f"Artık/akış oranı {artik_hareket_orani:.2f}; 3B paralaks tek homografiyi bozuyor "
                f"(iç-nokta {ic_oran:.2f})."
            )
        if titreme is not None:
            kanit.append(
                f"{FLICKER_ALT_HZ:.0f} Hz üstü parlaklık enerji payı %{titreme * 100:.0f} "
                f"(kare farkı std {parlaklik_fark_std:.2f})."
            )

        # --- ısı haritası: düşük artık = düzlemsel = şüpheli ----------------
        isi: np.ndarray | None = None
        if float(np.max(agirlik_izgara)) > 0:
            sigma = max(3.0, cw / 40.0)
            k = int(sigma * 4) | 1
            ag_b = cv2.GaussianBlur(agirlik_izgara, (k, k), sigma)
            ar_b = cv2.GaussianBlur(artik_izgara, (k, k), sigma)
            ort_artik = ar_b / (ag_b + 1e-6)
            duzlemsellik = 1.0 - normalize01(ort_artik)  # artık küçükse şüphe yüksek
            yogunluk = normalize01(ag_b)  # nokta olmayan bölgeler susturulur
            isi = np.clip(duzlemsellik * yogunluk, 0.0, 1.0).astype(np.float32)
            if isi.shape != (yuk, gen):
                isi = cv2.resize(isi, (gen, yuk), interpolation=cv2.INTER_LINEAR)
            isi = np.clip(isi, 0.0, 1.0).astype(np.float32)

        olcumler.update(
            {
                "homografi_ic_oran": ic_oran,
                "artik_piksel_medyan": artik_med,
                "artik_hareket_orani": artik_hareket_orani,
                "akis_buyuklugu_ort": akis_ort,
                "akis_yon_tutarliligi": yon_tut,
                "nokta_medyan": nokta_med,
                "skor_ic_oran": skor_ic,
                "skor_artik": skor_artik,
                "skor_titreme": skor_titreme,
            }
        )

        return ChannelResult(
            name=self.name,
            attack_score=skor,
            confidence=guven,
            evidence=kanit[:3],
            metrics=olcumler,
            heatmap=isi,
            attack_hint=SALDIRI_EKRAN_REPLAY,
        )
