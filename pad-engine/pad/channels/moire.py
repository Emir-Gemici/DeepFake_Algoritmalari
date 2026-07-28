"""
Moiré / ekran piksel ızgarası tespiti (2B FFT tabanlı).

FİZİKSEL GEREKÇE
----------------
Bir LCD/OLED panel kameraya gösterildiğinde iki periyodik ızgara üst üste biner:
panelin piksel-subpiksel ızgarası (frekans f_p) ve kamera sensörünün örnekleme
ızgarası (f_s). İki periyodik yapının çarpımı/örneklenmesi vuru (beat) frekansı
|f_p - f_s| üretir; bu düşük frekanslı bileşen gözle görülen moiré desenidir
(Nyquist üstü bileşenlerin katlanması = aliasing). Vuru deseni DAR BANTLI ve
YÖNLÜ olduğu için uzamsal frekans düzleminde DC dışında keskin, sınırlı sayıda
tepe olarak görünür. Panel ızgarası iki eksenli (satır+sütun) olduğundan bu
tepeler çoğu zaman eksene göre yansımalı çiftler hâlinde gelir.

Buna karşılık gerçek cilt dokusunun (gözenek, kırışıklık, tüy) güç spektrumu
doğal görüntülerdeki gibi geniş bantlı ve yaklaşık 1/f^alpha (izotropik, tepesiz)
davranır. Yani "tepe var mı" sorusu, cilt ile ekran arasında güçlü bir ayraçtır.

YÖNTEM
------
1. Yüz bölgesi (pay=0.15) ya da karenin merkez kare bölgesi alınır, griye
   çevrilir, 512x512'ye ölçeklenir, ortalaması çıkarılır.
2. 2B Hanning penceresi (kenar süreksizliğinin spektral sızıntısını, yani sahte
   "artı" şeklindeki eksen enerjisini engeller) + fft2 + fftshift + log(1+|F|).
3. Radyal ortalama profil (64 bant) çıkarılarak spektrum BEYAZLATILIR: doğal
   görüntünün izotropik 1/f eğilimi silinir, geriye yalnızca yöne bağlı
   (anizotropik) tepeler kalır.
4. 0.06 < f < 0.45 çevrim/piksel bandında NMS ile en güçlü K tepe bulunur;
   ana gösterge tepe_z = (tepe - bant ortalaması) / bant standart sapması.
5. Skor sigmoid_esik(tepe_z) ile üretilir; ızgara imzasını güçlendiren simetri
   ve çoklu tepe kanıtı en fazla +0.15 ek katkı verir.
6. Isı haritası: tepeleri izole eden bant geçiren maske ile ters FFT alınır;
   |ifft| zarfı moirénin görüntünün NERESİNDE güçlü olduğunu gösterir.

LİTERATÜR DAYANAĞI
------------------
- Patel, Han, Jain, "Secure Face Unlock: Spoof Detection on Smartphones",
  IEEE TIFS 2016 — replay saldırılarında moiré desenlerinin frekans analizi.
- Garcia & Queiroz, "Face-Spoofing 2D-Detection Based on Moiré-Pattern
  Analysis", IEEE TIFS 2015 — bant geçiren spektral tepe ölçütleri.
- Zhang, Yi, Lei, Li, "Face liveness detection by learning multispectral
  reflectance distributions" / NUAA & CASIA replay veri kümeleri — replay
  görüntülerinde yüksek frekans yapısının bozulması.
- Kang & Weiss, "Aliasing and moiré in digital imaging" — vuru frekansının
  |f_panel - f_sensor| olarak türetimi.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, normalize01, sigmoid_esik
from ..types import SALDIRI_EKRAN_REPLAY, AnalysisContext, ChannelResult, Frame

# --- analiz geometrisi -----------------------------------------------------
# 512: 0.002 çevrim/piksel frekans çözünürlüğü verir; 6.7 px periyotlu tipik
# moiré (f=0.15) ile komşu bantlar rahatlıkla ayrılır. 2'nin kuvveti olduğu için
# FFT hızlıdır (~15 ms).
FFT_BOYUT = 512
YUZ_PAYI = 0.15  # yüz kutusunun etrafında bırakılan pay (alın/yanak dokusu da girsin)

# Bant sınırları (çevrim/piksel). Alt sınır 0.06: bunun altında yüz hatları,
# gölge geçişleri ve aydınlatma gradyanı hâkim — moiré değil. Üst sınır 0.45:
# Nyquist'e (0.5) çok yakın bölge JPEG/sensör gürültüsü ve yeniden örnekleme
# artefaktlarıyla kirlidir, oradaki tepeler güvenilir değildir.
BANT_ALT = 0.06
BANT_UST = 0.45

# Radyal profil bant sayısı: 64 bant, 0..0.5 aralığını ~0.008 adımla örnekler;
# 1/f eğilimini yakalayacak kadar ince, tek bir moiré tepesini "profil" sanıp
# yutmayacak kadar kaba.
RADYAL_BANT_SAYISI = 64

# Beyazlatılmış spektrumun yumuşatma sigması. Hanning penceresinin ana lobu ~4
# bin geniş olduğundan GERÇEK bir tepe 2-3 piksele yayılır; buna karşılık ölçüm
# gürültüsü piksel başına bağımsızdır. σ=1 Gauss, gürültünün "çok sayıda örnek
# içinden en büyüğü" etkisiyle şişen z değerini bastırır, gerçek tepeyi korur.
SPEKTRUM_YUMUSATMA_SIGMA = 1.0

# --- tepe arama ------------------------------------------------------------
TEPE_SAYISI_K = 6  # incelenecek en güçlü tepe adedi
NMS_YARICAP_PX = 4  # tepeler birbirinden en az bu kadar uzak olmalı (bkz. ana lob)
GUCLU_TEPE_Z = 3.0  # "sayılabilir tepe" eşiği: gürültü zemininin ~3 sigma üstü

# --- skorlama --------------------------------------------------------------
# Beyazlatılmış + yumuşatılmış spektrumda temiz doğal dokuların bant içi en
# yüksek z değeri ampirik olarak 3-5 aralığında kalır (çok sayıda bağımsız
# örneğin maksimumu). Ekran replay'de tek bir moiré tepesi bile z>10 üretir.
# Eşik 6.0 bu iki dağılımın arasına konumlanır; keskinlik 0.55 ile z=6'da 0.50,
# z=9'da ~0.84, z=3'te ~0.16 skor elde edilir (yumuşak, kalibre edilebilir geçiş).
Z_ESIK = 6.0
Z_KESKINLIK = 0.55

# Izgara imzası bonusu: tek tepe tesadüfi olabilir; eksene göre yansımalı çift
# ve birden çok güçlü tepe, periyodik ızgara lehine EK kanıttır. Toplam etkisi
# bilinçli olarak küçük tutulur (skorun ana taşıyıcısı z olmalıdır).
BONUS_MAKS = 0.15
BONUS_SIMETRI_AGIRLIK = 0.6
BONUS_SAYI_AGIRLIK = 0.4
BONUS_HEDEF_TEPE_SAYISI = 3.0  # bu kadar güçlü tepede sayı bonusu doyar

# --- ölçüm koşulu / güven --------------------------------------------------
MIN_BOLGE_PX = 96  # bunun altındaki bölgede 512'ye büyütme sahte yapı riski taşır
BULANIKLIK_ESIK = 15.0  # Laplacian varyansı; altı "yüksek frekans yok" demektir
KARANLIK_ESIK = 40.0  # ortalama parlaklık (0-255); altında gürültü sinyali bastırır
GUVEN_ALT_SINIR = 0.30
GUVEN_UST_SINIR = 1.00

# --- ısı haritası ----------------------------------------------------------
HARITA_TEPE_SAYISI = 3  # maskeye alınacak en güçlü tepe adedi
HARITA_MASKE_SIGMA = 3.0  # frekans düzleminde tepe çevresi geçirgenlik yarıçapı
HARITA_BULANIKLIK_ORAN = 0.01  # kare kısa kenarına oranla son Gaussian sigması


def _analiz_bolgesi(kare: Frame) -> tuple[np.ndarray, int, int]:
    """
    Analiz bölgesini ve sol-üst köşesinin tam kare içindeki (x, y) konumunu verir.

    Yüz varsa `Frame.yuz_kirp(pay=0.15)`; yoksa karenin merkezindeki en büyük
    kare bölge (moiré yüzün dışında da olsa aynı ekran yüzeyindedir).
    """
    yukseklik, genislik = kare.bgr.shape[:2]
    if kare.face_bbox is not None:
        bolge = kare.yuz_kirp(pay=YUZ_PAYI)
        if bolge.shape[:2] != kare.bgr.shape[:2]:
            # yuz_kirp ile birebir aynı kırpma matematiği (konumu da lazım)
            x, y, w, h = kare.face_bbox
            dx, dy = int(w * YUZ_PAYI), int(h * YUZ_PAYI)
            return bolge, max(0, x - dx), max(0, y - dy)
        return bolge, 0, 0  # kutu geçersizdi, yuz_kirp tam kareye düştü
    kenar = min(yukseklik, genislik)
    x0 = (genislik - kenar) // 2
    y0 = (yukseklik - kenar) // 2
    return kare.bgr[y0 : y0 + kenar, x0 : x0 + kenar], x0, y0


def _spektrum(bolge_gri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pencerelenmiş 2B FFT: (karmaşık fftshift'li spektrum, log genlik)."""
    n = FFT_BOYUT
    yuksek, genis = bolge_gri.shape[:2]
    # INTER_AREA yalnızca küçültmede doğru anti-aliasing yapar; BÜYÜTMEDE
    # OpenCV'de nearest'a yakın davranıp piksel tekrarından SAHTE ızgara üretir.
    # Bu yüzden büyütme gerekiyorsa yumuşak interpolasyon kullanılır.
    kucultuyor = yuksek >= n and genis >= n
    yontem = cv2.INTER_AREA if kucultuyor else cv2.INTER_LINEAR
    g = cv2.resize(bolge_gri.astype(np.float32), (n, n), interpolation=yontem)
    g -= float(g.mean())
    pencere = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    spektrum = np.fft.fftshift(np.fft.fft2(g * pencere))
    log_genlik = np.log1p(np.abs(spektrum)).astype(np.float32)
    return spektrum, log_genlik


def _beyazlat(log_genlik: np.ndarray, f_rad: np.ndarray) -> np.ndarray:
    """Radyal ortalama profili çıkarır: izotropik 1/f eğilimi silinir."""
    n = RADYAL_BANT_SAYISI
    indeks = np.clip((f_rad / 0.5 * n).astype(np.int32), 0, n - 1).ravel()
    toplam = np.bincount(indeks, weights=log_genlik.ravel().astype(np.float64), minlength=n)
    adet = np.bincount(indeks, minlength=n).astype(np.float64)
    profil = (toplam / np.maximum(adet, 1.0)).astype(np.float32)
    beyaz = log_genlik - profil[indeks].reshape(log_genlik.shape)
    if SPEKTRUM_YUMUSATMA_SIGMA > 0:
        beyaz = cv2.GaussianBlur(beyaz, (0, 0), SPEKTRUM_YUMUSATMA_SIGMA)
    return beyaz


def _tepe_bul(z_harita: np.ndarray, adet: int) -> list[tuple[int, int, float]]:
    """Non-maximum suppression ile en güçlü tepeler: [(satir, sutun, z), ...]."""
    calisma = z_harita.copy()
    n = calisma.shape[0]
    tepeler: list[tuple[int, int, float]] = []
    for _ in range(adet):
        duz = int(np.argmax(calisma))
        r, c = divmod(duz, n)
        z = float(calisma[r, c])
        if not np.isfinite(z):
            break
        tepeler.append((r, c, z))
        r0, r1 = max(0, r - NMS_YARICAP_PX), min(n, r + NMS_YARICAP_PX + 1)
        c0, c1 = max(0, c - NMS_YARICAP_PX), min(n, c + NMS_YARICAP_PX + 1)
        calisma[r0:r1, c0:c1] = -np.inf
    return tepeler


def _simetri_olc(z_ham: np.ndarray, tepeler: list[tuple[int, int, float]]) -> float:
    """
    Izgara (lattice) simetrisi, 0..1.

    DİKKAT: Gerçek (reel) bir görüntünün genlik spektrumu Hermityen simetriktir,
    yani (-fy,-fx) noktası HER ZAMAN aynı değerdedir — bu simetriyi ölçmek bilgi
    taşımaz. Bilgi taşıyan, panelin iki eksenli ızgarasının ürettiği EKSENE GÖRE
    YANSIMA çiftidir: (fy, fx) tepesi varsa (fy, -fx) de tepe olmalıdır.
    Tepe eksen üzerindeyse (fx≈0 ya da fy≈0) yansıma Hermityen eşiyle çakışır,
    ölçüm dejenere olur; bu durumda nötr 0.5 verilir.
    """
    n = z_ham.shape[0]
    puanlar: list[float] = []
    for r, c, z in tepeler[:HARITA_TEPE_SAYISI]:
        if z < GUCLU_TEPE_Z or z <= 1e-6:
            continue
        yansima_c = (n - c) % n
        if abs(yansima_c - c) <= NMS_YARICAP_PX or abs(r - n // 2) <= NMS_YARICAP_PX:
            puanlar.append(0.5)  # dejenere: eksen üstü tepe
            continue
        r0, r1 = max(0, r - NMS_YARICAP_PX), min(n, r + NMS_YARICAP_PX + 1)
        c0 = max(0, yansima_c - NMS_YARICAP_PX)
        c1 = min(n, yansima_c + NMS_YARICAP_PX + 1)
        pencere = z_ham[r0:r1, c0:c1]
        es_z = float(np.max(pencere)) if pencere.size else 0.0
        puanlar.append(float(np.clip(es_z / z, 0.0, 1.0)))
    if not puanlar:
        return 0.0
    return float(np.mean(puanlar))


def _isi_haritasi(
    spektrum: np.ndarray,
    tepeler: list[tuple[int, int, float]],
    tepe_frekansi: float,
    bolge_boyut: tuple[int, int],
    kare_boyut: tuple[int, int],
    konum: tuple[int, int],
    kapi: float,
) -> np.ndarray:
    """
    Tepeleri izole eden bant geçiren maske ile ters FFT -> moiré zarfı.

    Maskeye tepe VE Hermityen eşi alınır (sonuç reel kalsın diye); |ifft| bu
    durumda doğrultulmuş (rectified) saçak verir, bu yüzden yarım periyot
    ölçeğinde Gauss ile zarfa dönüştürülür.
    """
    n = spektrum.shape[0]
    yukseklik, genislik = kare_boyut
    harita_tam = np.zeros((yukseklik, genislik), dtype=np.float32)
    secilen = [t for t in tepeler[:HARITA_TEPE_SAYISI] if t[2] >= GUCLU_TEPE_Z] or tepeler[:1]
    if not secilen:
        return harita_tam

    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    maske = np.zeros((n, n), dtype=np.float32)
    iki_sigma_kare = 2.0 * HARITA_MASKE_SIGMA**2
    for r, c, _z in secilen:
        for rr, cc in ((r, c), ((n - r) % n, (n - c) % n)):
            maske = np.maximum(maske, np.exp(-(((yy - rr) ** 2 + (xx - cc) ** 2) / iki_sigma_kare)))

    ters = np.fft.ifft2(np.fft.ifftshift(spektrum * maske))
    zarf = np.abs(ters).astype(np.float32)
    # doğrultma saçaklarını sil: yarım moiré periyodu kadar yumuşat
    periyot = 1.0 / max(tepe_frekansi, 1e-3)
    zarf = cv2.GaussianBlur(zarf, (0, 0), float(np.clip(periyot * 0.5, 1.0, 24.0)))

    ust = float(np.percentile(zarf, 99.0))
    zarf = np.clip(zarf / ust, 0.0, 1.0) if ust > 1e-12 else normalize01(zarf)

    bh, bw = bolge_boyut
    x0, y0 = konum
    x1, y1 = min(genislik, x0 + bw), min(yukseklik, y0 + bh)
    if x1 <= x0 or y1 <= y0:
        return harita_tam
    parca = cv2.resize(zarf, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    harita_tam[y0:y1, x0:x1] = parca * float(np.clip(kapi, 0.0, 1.0))
    sigma = max(2.0, min(yukseklik, genislik) * HARITA_BULANIKLIK_ORAN)
    harita_tam = cv2.GaussianBlur(harita_tam, (0, 0), sigma)
    return np.clip(harita_tam, 0.0, 1.0).astype(np.float32)


@kanal_kaydet
class MoireChannel(BaseChannel):
    """Ekran (LCD/OLED) piksel ızgarasının ürettiği moiré vuru desenini arar."""

    name = "moire"
    requires_video = False
    default_weight = 1.6
    aciklama = (
        "2B FFT ile beyazlatılmış spektrumda dar bantlı, yönlü moiré tepelerini "
        "ölçer; ekrandan video replay saldırısının en doğrudan fiziksel imzası."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        yukseklik, genislik = kare.bgr.shape[:2]
        bolge, x0, y0 = _analiz_bolgesi(kare)
        bh, bw = bolge.shape[:2]
        kisa_kenar = int(min(bh, bw))

        if kisa_kenar < 16:
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[f"Analiz bölgesi {kisa_kenar} piksel — moiré ölçümü için çok küçük."],
                metrics={"bolge_kenar_px": float(kisa_kenar)},
                attack_hint=SALDIRI_EKRAN_REPLAY,
                error="analiz bölgesi çok küçük",
            )

        bolge_gri = gri(bolge) if bolge.ndim == 3 else bolge
        parlaklik = float(np.mean(bolge_gri))
        laplacian_var = float(cv2.Laplacian(bolge_gri, cv2.CV_32F).var())

        # --- spektrum + beyazlatma ---
        spektrum, log_genlik = _spektrum(bolge_gri)
        n = FFT_BOYUT
        eksen = np.fft.fftshift(np.fft.fftfreq(n)).astype(np.float32)  # -0.5..0.5 çevrim/px
        f_rad = np.hypot(eksen[:, None], eksen[None, :]).astype(np.float32)
        bant = (f_rad > BANT_ALT) & (f_rad < BANT_UST)
        beyaz = _beyazlat(log_genlik, f_rad)

        bant_degerleri = beyaz[bant]
        bant_ort = float(np.mean(bant_degerleri))
        bant_std = float(np.std(bant_degerleri))
        if bant_std < 1e-6:  # tamamen düz görüntü (ör. sabit renk)
            bant_std = 1e-6
        z_ham = (beyaz - bant_ort) / bant_std

        # Hermityen eşler tepeyi iki kez saymasın diye yalnız üst yarı düzlem
        satirlar = np.arange(n)[:, None]
        sutunlar = np.arange(n)[None, :]
        yari_duzlem = (satirlar > n // 2) | ((satirlar == n // 2) & (sutunlar > n // 2))
        z_arama = np.where(bant & yari_duzlem, z_ham, -np.inf).astype(np.float32)

        tepeler = _tepe_bul(z_arama, TEPE_SAYISI_K)
        if not tepeler:
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=GUVEN_ALT_SINIR,
                evidence=["Frekans bandında ölçülebilir bileşen bulunamadı."],
                metrics={"bolge_kenar_px": float(kisa_kenar), "bant_std": bant_std},
                attack_hint=SALDIRI_EKRAN_REPLAY,
            )

        r0, c0, tepe_z = tepeler[0]
        ikinci_z = float(tepeler[1][2]) if len(tepeler) > 1 else 0.0
        tepe_sayisi = int(sum(1 for _r, _c, z in tepeler if z > GUCLU_TEPE_Z))

        # tepe/zemin oranı: HAM genlikte tepe ile bant medyanının oranı
        ham_genlik = np.abs(spektrum)
        bant_medyan = float(np.median(ham_genlik[bant]))
        tepe_orani = float(ham_genlik[r0, c0] / bant_medyan) if bant_medyan > 1e-12 else 0.0

        fy = float(eksen[r0])
        fx = float(eksen[c0])
        tepe_frekansi = float(np.hypot(fy, fx))
        tepe_periyodu = float(1.0 / max(tepe_frekansi, 1e-6))  # 512'lik ızgarada piksel
        olcek = float(max(bh, bw)) / float(n)  # 512 -> kaynak piksel dönüşümü
        tepe_periyodu_kaynak = tepe_periyodu * olcek
        tepe_acisi = float(np.degrees(np.arctan2(fy, fx)) % 180.0)
        simetri = _simetri_olc(z_ham, tepeler)

        # --- skor ---
        temel = sigmoid_esik(tepe_z, Z_ESIK, Z_KESKINLIK)
        sayi_norm = float(np.clip((tepe_sayisi - 1.0) / BONUS_HEDEF_TEPE_SAYISI, 0.0, 1.0))
        # bonus kapısı: z eşiğe yaklaşmadan ek kanıt skoru yukarı çekmesin
        kapi = float(np.clip(tepe_z / Z_ESIK, 0.0, 1.0))
        bonus = BONUS_MAKS * (BONUS_SIMETRI_AGIRLIK * simetri + BONUS_SAYI_AGIRLIK * sayi_norm) * kapi
        skor = float(np.clip(temel + bonus, 0.0, 1.0))

        # --- güven ---
        guven = 1.0
        if kisa_kenar < MIN_BOLGE_PX:
            guven *= float(np.clip(kisa_kenar / MIN_BOLGE_PX, 0.35, 1.0))
        if bh < n or bw < n:  # büyütme yapıldı: yorumlama payı azalır
            guven *= 0.9
        if laplacian_var < BULANIKLIK_ESIK:
            guven *= float(np.clip(laplacian_var / BULANIKLIK_ESIK, 0.35, 1.0))
        if parlaklik < KARANLIK_ESIK:
            guven *= float(np.clip(parlaklik / KARANLIK_ESIK, 0.35, 1.0))
        if kare.face_bbox is None:  # yüz yok: bölge seçimi varsayımsal
            guven *= 0.8
        guven = float(np.clip(guven, GUVEN_ALT_SINIR, GUVEN_UST_SINIR))

        # --- kanıt ---
        kanit: list[str] = []
        if tepe_z >= GUCLU_TEPE_Z:
            kanit.append(
                f"Spektrumda {tepe_frekansi:.3f} çevrim/piksel (≈{tepe_periyodu:.1f} px periyot, "
                f"{tepe_acisi:.0f}° yön) konumunda z={tepe_z:.1f} gücünde dar tepe."
            )
        else:
            kanit.append(
                f"Bant içinde belirgin tepe yok (en güçlü z={tepe_z:.1f}); spektrum geniş bantlı, "
                "doğal doku ile uyumlu."
            )
        if tepe_sayisi >= 2:
            kanit.append(
                f"z>{GUCLU_TEPE_Z:.0f} olan {tepe_sayisi} tepe, eksen simetrisi {simetri:.2f} — "
                "düzenli piksel ızgarası imzası."
            )
        kanit.append(
            f"Tepe/zemin genlik oranı {tepe_orani:.1f}; kaynak görüntüde saçak aralığı "
            f"≈{tepe_periyodu_kaynak:.1f} piksel."
        )

        harita = _isi_haritasi(
            spektrum,
            tepeler,
            tepe_frekansi,
            (bh, bw),
            (yukseklik, genislik),
            (x0, y0),
            kapi,
        )

        return ChannelResult(
            name=self.name,
            attack_score=skor,
            confidence=guven,
            evidence=kanit[:3],
            metrics={
                "tepe_z": float(tepe_z),
                "ikinci_tepe_z": ikinci_z,
                "tepe_orani": tepe_orani,
                "tepe_sayisi": float(tepe_sayisi),
                "simetri": simetri,
                "tepe_frekansi": tepe_frekansi,
                "tepe_periyodu_px": tepe_periyodu,
                "tepe_periyodu_kaynak_px": tepe_periyodu_kaynak,
                "tepe_acisi": tepe_acisi,
                "temel_skor": float(temel),
                "bonus": float(bonus),
                "bant_std": bant_std,
                "bolge_kenar_px": float(kisa_kenar),
                "laplacian_var": laplacian_var,
                "ortalama_parlaklik": parlaklik,
                "olcek_katsayisi": olcek,
            },
            heatmap=harita,
            attack_hint=SALDIRI_EKRAN_REPLAY,
        )
