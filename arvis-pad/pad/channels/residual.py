"""
Yüksek geçiren (Gaussian) artık analizi kanalı — Kart 6.

Matematik
---------
Görüntünün yumuşatılmış hâli çıkarılarak yüksek geçiren artık elde edilir:

    R_σ = I − G_σ * I

`G_σ` Gaussian çekirdeğidir; `I − G_σ*I` bir *bant sınırlı yüksek geçiren*
süzgeçtir (Gaussian'ın farkı, DoG ailesinin tek terimli hâli). Artık görüntü
sahnenin parlaklık yapısını atar, geriye yalnızca şunları bırakır:

  * sensör gürültüsü (okuma gürültüsü + PRNU),
  * keskinleştirme (unsharp mask) halkalanması,
  * üretici model (GAN/difüzyon) ve yeniden örnekleme artefaktları,
  * ekran piksel ızgarası / yazıcı tram deseni gibi ince periyodik desenler.

Artık üzerinde kartta verilen üç dağılım ölçüsü hesaplanır:

    σ²_R = Var(R)                      (yüksek frekans enerjisi)
    K_R  = E[(R−μ)⁴] / σ⁴_R            (basıklık, normal dağılımda 3)
    H_R  = −Σ_i p_i log₂ p_i           (64 kutu, log₂64'e bölünerek 0..1)

ve ek olarak çarpıklık E[(R−μ)³]/σ³ ile Sobel/Laplacian gradyan istatistikleri.

Neden saldırıyı ele verir
-------------------------
1. **Enerji kaybı.** Ekrandan replay ya da baskı yeniden yakalamada sinyal iki
   optik + iki örnekleme zincirinden geçer; MTF'lerin çarpımı yüksek frekansı
   bastırır. Ölçtüğümüz bant: gerçek yüz bölgesinde σ²_R ≈ 246–275, ekran
   replay'de 14–21, poster baskıda 2.7–7.5 (aşağıdaki sabitlere bakınız).
2. **Dağılım şekli.** Doğal sensör gürültüsü + doku, kenarlar yüzünden ağır
   kuyrukludur ama aşırı değildir (ölçüm: K_R ≈ 6.3–6.9). Yeniden yakalama /
   aşırı yumuşatma / GenAI çıktısı artığı seyrekleştirir: gürültü tabanı yok
   olur, geriye yalnızca güçlü kenarlar kalır ve K_R 10–14'e fırlar. Ters yön
   de anormaldir: sentetik periyodik desen basıklığı 1.2–2.0'a (normalin
   altına, platikurtik) indirir. Bu yüzden |K_R − beklenen| üzerinden tek yönlü
   sigmoid kurulur.
3. **Yön yığılması.** Doğal bir sahnede gradyan yönleri yayılıdır (ölçülen
   normalize yön entropisi 0.997–1.000). LCD piksel ızgarası, tarama çizgisi ya
   da yazıcı tramı enerjiyi belirli açılara yığar: ekran replay örneklerinde
   0.924–0.974, sentetik çizgi ızgarasında 0.00–0.92.
4. **Ölçekler arası tutarlılık.** Beyaz gürültüde Var(R_0.8)/Var(R_3.2) sabit
   bir orana (ölçüldü: 0.643) oturur; doğal fotoğrafta 0.41–0.44'tür. Yeniden
   örnekleme (upsampling) en yüksek frekansı orantısız sildiği için bu oran
   çöker: 3x upsample 0.031, ekran replay 0.078–0.104, poster 0.014–0.020.

Mevcut `sikistirma` kanalından farkı (TEKRAR YOK)
------------------------------------------------
`compression.py` artık olarak **medyan(3x3)** kullanır ve yalnızca artığın
*yerel genliğini* ölçer (blok std haritası, dayanıklı değişim katsayısı).
Bu kanal ise:
  * artığı **Gaussian** yüksek geçirenle üretir — medyan süzgeç doğrusal
    değildir ve öncelikle impuls (tuz-biber, sıcak piksel) gürültüsüne
    duyarlıdır; Gaussian artık ise bant sınırlı yumuşatma ve yeniden
    örnekleme artefaktlarına duyarlıdır,
  * genliği değil dağılımın **şeklini** ölçer (varyans, basıklık, çarpıklık,
    entropi) — `sikistirma` bu momentlerin hiçbirini hesaplamaz,
  * **çoklu ölçek** (σ = 0.8 / 1.6 / 3.2) çalışır ve ölçekler arası enerji
    bozunumunu ölçer — `sikistirma` tek ölçeklidir,
  * artığın üzerinde **gradyan yön histogramı** çıkarır; `sikistirma`'daki 8x8
    ızgara ölçümü JPEG blok fazına kilitlidir, buradaki yön ölçümü ise periyodu
    ne olursa olsun her türlü yönlü periyodik dokuyu (ekran/tram) yakalar.

Dürüstlük notu: düşük kaliteli tek-kat JPEG bu kanalın ölçtüğü şeyleri fazla
bozmaz (ölçüm: eval'deki `dusuk_kalite_jpeg` saldırılarında skor ~0.15 kalır) —
o saldırı tipi `sikistirma` kanalının işidir. Bu kanal yumuşatma/yeniden
örnekleme/yönlü desen üzerine uzmandır; karanlık, düşük kontrastlı ya da
hareket bulanıklığı olan karelerde `confidence` bilinçli olarak düşürülür.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, normalize01, sigmoid_esik
from ..types import SALDIRI_DEEPFAKE, AnalysisContext, ChannelResult

# --- artık ölçekleri -------------------------------------------------------
# σ=0.8 en yüksek frekans bandı (piksel ölçeği gürültü), σ=3.2 daha geniş bant.
# Ana ölçek 1.6: cilt mikro dokusu ile sensör gürültüsünün birlikte yaşadığı,
# ekran/tram desenlerinin de düştüğü banttır.
SIGMALAR: tuple[float, float, float] = (0.8, 1.6, 3.2)
ANA_SIGMA = 1.6

# --- dağılım histogramı ----------------------------------------------------
HIST_KUTU = 64  # H_R için kutu sayısı (kart: 64)
# Histogram sınırları μ ± 4σ'ya sabitlenir: entropi böylece genlikten bağımsız,
# yalnızca DAĞILIM ŞEKLİNE duyarlı olur. Doğrulama: saf normal gürültüde
# beklenen değer (log2(σ)+2.047 − log2(8σ/64))/6 = 0.8412; ölçülen 0.8412.
HIST_SIGMA_ARALIK = 4.0

# --- gradyan yön histogramı ------------------------------------------------
YON_KUTU = 18  # 0..180°, 10°'lik kutular (kart: 18 kutu)
# Ölçülen normalize yön entropisi bandı:
#   saf beyaz gürültü 0.9999, gerçek yüz (24 örnek) 1.0000, karanlık kare 0.9994,
#   3x upsample 0.9968  |  ekran replay (8 örnek) 0.924–0.974,
#   sentetik çizgi ızgarası (genlik 12) 0.9234, sert kare dalga ızgara 0.0000.
# Doğal taban (0.9968) ile ekran replay tavanı (0.974) arasındaki boşluğun
# ortası: 0.978. Keskinlik 120 -> 0.99'da 0.19, 0.974'te 0.62, 0.93'te 1.00.
GRADYAN_ENTROPI_ESIK = 0.978
GRADYAN_ENTROPI_KESKINLIK = 120.0

# --- basıklık (K_R) --------------------------------------------------------
# Doğal fotoğraf artığının beklenen basıklığı. Ölçüm: eval gerçek kümesi (24
# örnek) 6.34–6.91 (medyan 6.67); g000 türevleri: +gürültü 6.33, unsharp 6.23,
# karanlık 6.47. Normal dağılım 3.0'dır; doğal görüntü kenarlar yüzünden daha
# ağır kuyrukludur.
KURTOSIS_BEKLENEN = 6.6
# |K_R − beklenen| sapması. Ölçülen aralık: gerçek 0.07–0.31; düşük kaliteli
# JPEG saldırısı 0.85–1.65; saf gürültü 3.6; ekran replay 3.3–7.1; poster
# 3.5–5.9; blur σ=2 4.5; bilateral 6.9; sert ızgara 4.6–5.1. Erişilebilir
# aralık ~0–7; eşik ortaya (3.0) kondu.
KURTOSIS_SAPMA_ESIK = 3.0
KURTOSIS_SAPMA_KESKINLIK = 1.0

# --- artık varyansı (σ²_R) -------------------------------------------------
# Varyans birkaç kat büyüklük mertebesi kapladığı için log10(1+σ²_R) üzerinden
# eşiklenir. Ölçülen log10(1+σ²_R): düz alan 0.00, poster baskı 0.57–0.93,
# saf zayıf gürültü (σ=3) 0.96, 3x upsample 1.23, ekran replay 1.18–1.35,
# blur σ=1 1.38, düşük kaliteli JPEG saldırısı 2.26–2.38, gerçek yüz 2.39–2.44,
# unsharp 2.86, sert ızgara 3.24. Erişilebilir aralık ~0–3.2; eşik hem aralığın
# ortasına hem de gerçek (2.39) ile replay (1.35) arasındaki boşluğa denk gelen
# 1.70'e (σ²_R ≈ 49) kondu.
VARYANS_LOG_ESIK = 1.70
VARYANS_LOG_KESKINLIK = 3.0

# --- ölçek bozunumu --------------------------------------------------------
# Var(R_0.8)/Var(R_3.2). Ölçülen: beyaz gürültü 0.643 (üst sınır, gürültünün
# beyazlığından gelen sabit), gerçek yüz 0.413–0.442, unsharp 0.510, JPEG q25
# 0.264, düşük kaliteli JPEG saldırısı 0.315–0.394, ekran replay 0.078–0.104,
# 3x upsample 0.031, poster baskı 0.014–0.020, blur σ=2 0.015.
# Erişilebilir aralık 0–0.64; eşik ortasına yakın ve gerçek/replay boşluğunda.
BOZUNUM_ESIK = 0.25
BOZUNUM_KESKINLIK = 14.0

# --- füzyon ağırlıkları (kart) ---------------------------------------------
AGIRLIK_GRADYAN_ENTROPI = 0.30  # en spesifik iz: yapay yön yığılması
AGIRLIK_KURTOSIS = 0.25
AGIRLIK_VARYANS = 0.25
AGIRLIK_BOZUNUM = 0.20

# --- güven parametreleri ---------------------------------------------------
GUVEN_TABAN = 0.90
MIN_BOLGE_KENAR = 64.0  # altında moment istatistiği güvenilmez
IYI_BOLGE_KENAR = 160.0  # üstünde tam güven
KARANLIK_ESIK = 30.0  # bölge ortalama parlaklığı (0-255)
PARLAMA_ESIK = 240.0
IYI_KONTRAST_STD = 22.0  # bölge std'si bunun altındaysa güven orantılı düşer
# Yapı tensörü anizotropisi (ham gri üzerinde): doğal/odaksız yüzde 0.03–0.05,
# yatay hareket bulanıklığında 0.67 ölçülmüştü (bkz. sharpness.py kalibrasyonu).
ANIZOTROPI_ESIK = 0.45
GUVEN_VIDEO_CARPANI = 0.80  # video kodeği yüksek frekansı zaten kırpar
YUZ_YOK_CARPANI = 0.85
YUZ_PAYI = 0.15  # yüz kutusuna eklenen kenar payı
MIN_STD = 1e-3  # bunun altında artık pratikte sıfırdır, ölçüm anlamsız

# --- ısı haritası ----------------------------------------------------------
ISI_BLOK = 16  # yerel enerji penceresi (piksel)
ISI_Z_KIRP = 4.0  # |z| bu değerde doyar
ISI_TABAN = 0.35  # skor düşükken harita sönük kalsın


def _artik(g: np.ndarray, sigma: float) -> np.ndarray:
    """R_σ = I − G_σ * I  (yüksek geçiren artık)."""
    yumusak = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    return g - yumusak


def _dagilim_olcumleri(r: np.ndarray) -> tuple[float, float, float, float]:
    """
    Artığın dağılım momentleri: (σ²_R, K_R, çarpıklık, H_R).

    K_R merkezî 4. momentin σ⁴'e oranıdır (fazlalık DEĞİL: normal dağılımda 3).
    H_R, μ ± 4σ aralığına kırpılmış 64 kutuluk histogramın Shannon entropisidir
    ve log₂(64)=6 bit'e bölünerek 0..1'e normalize edilir.
    """
    x = r.reshape(-1).astype(np.float64)
    mu = float(x.mean())
    varyans = float(x.var())
    sd = float(np.sqrt(varyans))
    if sd < MIN_STD:
        return varyans, float("nan"), float("nan"), 0.0
    z = (x - mu) / sd
    kurtosis = float(np.mean(z**4))
    carpiklik = float(np.mean(z**3))
    alt, ust = mu - HIST_SIGMA_ARALIK * sd, mu + HIST_SIGMA_ARALIK * sd
    hist, _ = np.histogram(np.clip(x, alt, ust), bins=HIST_KUTU, range=(alt, ust))
    p = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    p = p[p > 0.0]
    entropi = float(-(p * np.log2(p)).sum() / np.log2(HIST_KUTU))
    return varyans, kurtosis, carpiklik, entropi


def _gradyan_olcumleri(r: np.ndarray) -> tuple[float, float, float, float, float]:
    """
    Artık üzerindeki gradyan istatistikleri.

    Döndürür: (sobel_ort, sobel_std, laplacian_var, yon_entropisi, yon_tepesi).

    Yön histogramı gradyan BÜYÜKLÜĞÜ ile ağırlıklandırılır: düz bölgelerdeki
    yuvarlama gürültüsü histogramı doldurup entropiyi sahte biçimde
    yükseltmesin. Açı 0..180°'ye indirgenir (yön değil eksen önemlidir).
    """
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    buyukluk = cv2.magnitude(gx, gy)
    laplacian_var = float(cv2.Laplacian(r, cv2.CV_32F, ksize=3).var())
    sobel_ort = float(buyukluk.mean())
    sobel_std = float(buyukluk.std())

    aci = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    hist, _ = np.histogram(
        aci.reshape(-1),
        bins=YON_KUTU,
        range=(0.0, 180.0),
        weights=buyukluk.reshape(-1).astype(np.float64),
    )
    toplam = float(hist.sum())
    if toplam <= 1e-12:  # tamamen düz bölge: yön bilgisi yok, tarafsız değerler
        return sobel_ort, sobel_std, laplacian_var, 1.0, 1.0 / YON_KUTU
    p = hist / toplam
    yon_tepesi = float(p.max())
    pp = p[p > 0.0]
    yon_entropisi = float(-(pp * np.log2(pp)).sum() / np.log2(YON_KUTU))
    return sobel_ort, sobel_std, laplacian_var, yon_entropisi, yon_tepesi


def _anizotropi(g: np.ndarray) -> float:
    """
    Ham görüntü gradyan yapı tensörünün yönelim keskinliği: (λ1−λ2)/(λ1+λ2).

    Hareket bulanıklığı enerjiyi tek eksene sıkıştırdığı için 1'e yaklaşır;
    yalnızca güven düşürmek için kullanılır (skora girmez).
    """
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx = float((gx * gx).mean())
    jyy = float((gy * gy).mean())
    jxy = float((gx * gy).mean())
    iz = jxx + jyy
    if iz <= 1e-9:
        return 0.0
    fark = float(np.sqrt(max((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0)))
    return float(np.clip(fark / iz, 0.0, 1.0))


def _blok_rms(r: np.ndarray, blok: int = ISI_BLOK) -> np.ndarray | None:
    """|R| haritasının blok bazlı RMS enerjisi (bh x bw)."""
    h, w = r.shape[:2]
    bh, bw = h // blok, w // blok
    if bh < 2 or bw < 2:
        return None
    kare = (r[: bh * blok, : bw * blok].astype(np.float32)) ** 2
    bloklar = kare.reshape(bh, blok, bw, blok).transpose(0, 2, 1, 3).reshape(bh, bw, blok * blok)
    return np.sqrt(bloklar.mean(axis=2)).astype(np.float32)


@kanal_kaydet
class ResidualChannel(BaseChannel):
    """Gaussian yüksek geçiren artığın dağılım şekli ve gradyan istatistikleri."""

    name = "residual"
    requires_video = False
    default_weight = 1.1
    aciklama = (
        "R = I − G_σ*I artığının varyans/basıklık/entropi dağılımını ve gradyan "
        "yön histogramını ölçerek yumuşatma, yeniden örnekleme ve ekran/yazıcı "
        "kaynaklı yönlü desen izlerini arar."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        bgr = kare.bgr
        g_tam = (bgr if bgr.ndim == 2 else gri(bgr)).astype(np.float32)
        H, W = g_tam.shape[:2]

        # --- 1) çoklu ölçek artık (tam kare üzerinde: kırpma kenarı yapay
        #        yüksek frekans üretmesin) ---------------------------------
        artiklar = {s: _artik(g_tam, s) for s in SIGMALAR}
        r_ana = artiklar[ANA_SIGMA]

        # --- 2) ölçüm bölgesi: yüz varsa yüz (payla), yoksa tam kare -------
        dilim, yuz_var = self._olcum_dilimi(kare, H, W)
        bolge = g_tam[dilim]
        r_bolge = r_ana[dilim]
        bolge_kenar = float(min(bolge.shape[:2]))

        # --- 3) dağılım ve gradyan ölçümleri -------------------------------
        varyans, kurtosis, carpiklik, entropi = _dagilim_olcumleri(r_bolge)
        if not np.isfinite(kurtosis):
            # Bölge tamamen düz: artık sıfır, hiçbir moment tanımlı değil.
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=[
                    f"Ölçüm bölgesinde Gaussian artık pratikte sıfır "
                    f"(σ²_R={varyans:.2e}); dağılım momentleri tanımsız."
                ],
                metrics={
                    "residual_varyans": varyans,
                    "bolge_kenar_piksel": bolge_kenar,
                    "yuz_bulundu": float(yuz_var),
                },
                attack_hint=SALDIRI_DEEPFAKE,
            )

        sobel_ort, sobel_std, laplacian_var, gradyan_entropisi, gradyan_yon_tepesi = _gradyan_olcumleri(r_bolge)

        varyans_s08 = float(artiklar[SIGMALAR[0]][dilim].var())
        varyans_s32 = float(artiklar[SIGMALAR[2]][dilim].var())
        olcek_bozunumu = float(varyans_s08 / (varyans_s32 + 1e-6))

        # --- 4) alt skorlar -------------------------------------------------
        # sigmoid_esik artan değerde artar; "düşük olması şüpheli" ölçümlerde
        # ölçüm ve eşik birlikte negatiflenir (eşiğin okunabilirliği korunur).
        varyans_log = float(np.log10(max(varyans, 0.0) + 1.0))
        kurtosis_sapmasi = float(abs(kurtosis - KURTOSIS_BEKLENEN))

        skor_gradyan = sigmoid_esik(
            -gradyan_entropisi, -GRADYAN_ENTROPI_ESIK, GRADYAN_ENTROPI_KESKINLIK
        )
        skor_kurtosis = sigmoid_esik(kurtosis_sapmasi, KURTOSIS_SAPMA_ESIK, KURTOSIS_SAPMA_KESKINLIK)
        skor_varyans = sigmoid_esik(-varyans_log, -VARYANS_LOG_ESIK, VARYANS_LOG_KESKINLIK)
        skor_bozunum = sigmoid_esik(-olcek_bozunumu, -BOZUNUM_ESIK, BOZUNUM_KESKINLIK)

        # Ağırlıklı KARESEL ortalama (L2). Düz aritmetik ortalamada tek başına
        # kesin olan bir kanıt (ör. saf yön yığılması) diğer üç terimin içinde
        # boğuluyordu; karesel ortalama düşük skorları düşük tutar (dört terim
        # de 0.1 ise sonuç yine 0.1) ama tek güçlü terimin görünmesine izin verir.
        agirliklar = np.array(
            [AGIRLIK_GRADYAN_ENTROPI, AGIRLIK_KURTOSIS, AGIRLIK_VARYANS, AGIRLIK_BOZUNUM],
            dtype=np.float64,
        )
        skorlar = np.array([skor_gradyan, skor_kurtosis, skor_varyans, skor_bozunum], dtype=np.float64)
        attack_score = float(np.sqrt(float(np.sum(agirliklar * skorlar**2)) / float(agirliklar.sum())))

        # --- 5) güven --------------------------------------------------------
        parlaklik = float(bolge.mean())
        kontrast = float(bolge.std())
        anizotropi = _anizotropi(bolge)
        # Hareket bulanıklığı: enerji tek eksende YIĞILMIŞ ve yüksek frekans
        # ZAYIF. Izgara deseni de anizotropiktir ama enerji ekler, bu yüzden
        # ikinci koşul iki durumu ayırır.
        hareket_bulanikligi = bool(anizotropi > ANIZOTROPI_ESIK and varyans_log < VARYANS_LOG_ESIK)

        guven = GUVEN_TABAN
        notlar: list[str] = []
        if not yuz_var:
            guven *= YUZ_YOK_CARPANI
        if ctx.video_mu or str(ctx.meta.get("tur", "")) == "video":
            guven *= GUVEN_VIDEO_CARPANI
            notlar.append("video kodeği yüksek frekansı zaten kırpıyor")
        # Çözünürlük: küçük bölgede momentler ve yön histogramı gürültülüdür.
        guven *= float(
            np.clip((bolge_kenar - MIN_BOLGE_KENAR) / (IYI_BOLGE_KENAR - MIN_BOLGE_KENAR), 0.25, 1.0)
        )
        if parlaklik < KARANLIK_ESIK or parlaklik > PARLAMA_ESIK:
            # Karanlıkta sinyal gürültü tabanına gömülür, patlamış pozlamada
            # kırpılır: her iki durumda σ²_R yapay olarak düşer.
            guven *= 0.40
            notlar.append(f"pozlama sorunlu (ortalama parlaklık {parlaklik:.0f})")
        guven *= float(np.clip(kontrast / IYI_KONTRAST_STD, 0.30, 1.0))
        if hareket_bulanikligi:
            # Yönlü bulanıklık hem yön entropisini düşürür hem varyansı kırar:
            # bu kanalın iki ana terimini birden taklit eder, güven yarılanır.
            guven = min(guven, 0.45)
            notlar.append(f"yönlü (hareket) bulanıklık şüphesi, anizotropi {anizotropi:.2f}")
        guven = float(np.clip(guven, 0.0, 1.0))

        # --- 6) ısı haritası --------------------------------------------------
        heatmap = self._isi_haritasi(r_ana, attack_score)

        # --- 7) kanıt ---------------------------------------------------------
        kanit: list[str] = []
        kanit.append(
            f"Gaussian artığı (σ={ANA_SIGMA}) varyansı σ²_R={varyans:.1f}, "
            f"basıklık K_R={kurtosis:.2f} (doğal fotoğrafta ~6.3-6.9; normal dağılım 3.0), "
            f"entropi H_R={entropi:.3f}."
        )
        if skor_gradyan >= 0.5:
            kanit.append(
                f"Gradyan yön entropisi {gradyan_entropisi:.3f} (doğal sahnede ≥{GRADYAN_ENTROPI_ESIK:.3f}); "
                f"yönler belirli açılarda yığılmış (en yoğun kutu payı "
                f"{gradyan_yon_tepesi:.3f}, düzgün dağılımda {1.0 / YON_KUTU:.3f}) — yapay ızgara izi."
            )
        elif skor_bozunum >= 0.5 or skor_varyans >= 0.5:
            kanit.append(
                f"Yüksek frekans enerjisi orantısız düşük: ölçekler arası bozunum "
                f"Var(R_0.8)/Var(R_3.2)={olcek_bozunumu:.3f} (doğal fotoğrafta 0.41-0.44, "
                f"beyaz gürültüde 0.64) — yumuşatma/yeniden örnekleme ile uyumlu."
            )
        else:
            kanit.append(
                f"Yön entropisi {gradyan_entropisi:.3f} ve ölçek bozunumu {olcek_bozunumu:.3f} "
                f"doğal bantta; artık dağılımı sensör gürültüsüyle uyumlu."
            )
        if notlar:
            kanit.append("Ölçüm koşulu zayıf: " + ", ".join(notlar) + ".")
        elif skor_kurtosis >= 0.5:
            kanit.append(
                f"Basıklık sapması |K_R−{KURTOSIS_BEKLENEN:.1f}|={kurtosis_sapmasi:.2f} "
                f"(eşik {KURTOSIS_SAPMA_ESIK:.1f}): gürültü tabanı silinmiş, geriye yalnızca "
                f"güçlü kenarlar kalmış."
            )
        kanit = kanit[:3]

        metrics = {
            "residual_varyans": varyans,
            "residual_kurtosis": kurtosis,
            "residual_carpiklik": carpiklik,
            "residual_entropi": entropi,
            "residual_varyans_log10": varyans_log,
            "residual_varyans_s08": varyans_s08,
            "residual_varyans_s32": varyans_s32,
            "olcek_bozunumu": olcek_bozunumu,
            "kurtosis_sapmasi": kurtosis_sapmasi,
            "sobel_ort": sobel_ort,
            "sobel_std": sobel_std,
            "laplacian_var": laplacian_var,
            "gradyan_entropisi": gradyan_entropisi,
            "gradyan_yon_tepesi": gradyan_yon_tepesi,
            "skor_gradyan_entropi": skor_gradyan,
            "skor_kurtosis": skor_kurtosis,
            "skor_varyans": skor_varyans,
            "skor_bozunum": skor_bozunum,
            "anizotropi": anizotropi,
            "hareket_bulanikligi": 1.0 if hareket_bulanikligi else 0.0,
            "parlaklik_ort": parlaklik,
            "kontrast_std": kontrast,
            "bolge_kenar_piksel": bolge_kenar,
            "yuz_bulundu": float(yuz_var),
        }

        return ChannelResult(
            name=self.name,
            attack_score=attack_score,
            confidence=guven,
            evidence=kanit,
            metrics=metrics,
            heatmap=heatmap,
            attack_hint=SALDIRI_DEEPFAKE,
        )

    # --- yardımcılar ---------------------------------------------------------
    @staticmethod
    def _olcum_dilimi(kare, H: int, W: int) -> tuple[tuple[slice, slice], bool]:
        """Yüz kutusu (payla) varsa onun dilimini, yoksa tam kareyi döndürür."""
        if kare.face_bbox is None:
            return (slice(0, H), slice(0, W)), False
        x, y, w, h = kare.face_bbox
        dx, dy = int(w * YUZ_PAYI), int(h * YUZ_PAYI)
        x0, y0 = max(0, int(x) - dx), max(0, int(y) - dy)
        x1, y1 = min(W, int(x + w) + dx), min(H, int(y + h) + dy)
        # Çok küçük/bozuk kutuda tam kareye düş: moment istatistiği için
        # yeterli örnek gerekir.
        if (x1 - x0) < MIN_BOLGE_KENAR or (y1 - y0) < MIN_BOLGE_KENAR:
            return (slice(0, H), slice(0, W)), False
        return (slice(y0, y1), slice(x0, x1)), True

    @staticmethod
    def _isi_haritasi(r: np.ndarray, skor: float) -> np.ndarray | None:
        """
        |R| yerel enerjisinin dayanıklı |z| haritası.

        16x16 bloklarda RMS enerji hesaplanır, medyan + MAD ile robust
        standartlaştırılır ve |z| alınır: beklenenden hem ANORMAL YÜKSEK
        (ekran ızgarası, tram deseni, yapıştırma kenarı) hem ANORMAL DÜŞÜK
        (aşırı yumuşatılmış / yeniden üretilmiş bölge) yerler sıcak görünür.
        Harita tam kare boyutuna büyütülür ve kanalın kendi skoruyla ölçeklenir
        (gerçek görüntüde sönük kalsın).
        """
        enerji = _blok_rms(r)
        if enerji is None:
            return None
        degerler = enerji.reshape(-1).astype(np.float64)
        medyan = float(np.median(degerler))
        mad = float(np.median(np.abs(degerler - medyan))) * 1.4826
        if mad < 1e-6:  # tüm bloklar aynı: sapma haritası anlamsız
            return None
        z = np.abs(enerji - medyan) / mad
        harita = np.clip(z / ISI_Z_KIRP, 0.0, 1.0).astype(np.float32)
        h, w = r.shape[:2]
        harita = cv2.resize(harita, (w, h), interpolation=cv2.INTER_CUBIC)
        harita = cv2.GaussianBlur(harita, (0, 0), sigmaX=ISI_BLOK * 0.6)
        harita *= ISI_TABAN + (1.0 - ISI_TABAN) * float(np.clip(skor, 0.0, 1.0))
        return np.clip(harita, 0.0, 1.0).astype(np.float32)
