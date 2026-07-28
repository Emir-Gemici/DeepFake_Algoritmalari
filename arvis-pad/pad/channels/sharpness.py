"""
Odak, yüksek frekans enerjisi ve DÜZLEMSELLİK kanalı.

Fiziksel gerekçe
----------------
Bir sunum saldırısında (basılı poster, ekrandan replay) görüntü iki kez
örneklenir: sahne önce saldırganın kamerasıyla/yazıcısıyla bir yüzeye
kaydedilir, sonra bu yüzey doğrulama kamerasıyla yeniden çekilir. Ardışık iki
optik + örnekleme zinciri, modülasyon transfer fonksiyonlarının (MTF) çarpımı
demektir; her MTF yüksek frekansta 1'in altına düştüğü için toplam sistem
bandı daralır ve Nyquist'e yakın enerji geri dönülmez biçimde kaybolur
(Gonzalez & Woods, *Digital Image Processing*, örnekleme ve MTF bölümleri).
Bu yüzden yeniden yakalanan yüzlerde yüksek frekans payı sistematik olarak
düşüktür.

İkinci ve ayırt ediciliği daha yüksek olan ipucu DÜZLEMSELLİK'tir. Kâğıt ya da
LCD panel DÜZ bir yüzeydir: tüm noktaları kameraya yaklaşık aynı uzaklıktadır,
dolayısıyla aynı odak düzlemindedir ve üstelik ortamın kendi dokusu (kâğıt
grenı, panel piksel ızgarası, ekran gürültüsü) tüm alana DÜZGÜN bir yüksek
frekans tabanı ekler. Sonuç: keskinlik haritası her yerde neredeyse aynıdır.
Buna karşılık gerçek bir yüz 3B'dir; burun ile kulak arasındaki derinlik farkı
tipik portre alan derinliğinde (f/2–f/4, 0.3–1 m) net biçimde ölçülebilir bir
keskinlik değişimi yaratır, ayrıca göz/kirpik gibi yüksek detaylı bölgelerle
yanak gibi düz bölgeler arasında doğal bir doku farkı vardır. Bu yaklaşım
"focus/defocus based liveness" literatürünün (Kim ve ark., *Face liveness
detection based on variable focusing*, ICB 2013) tek kareye indirgenmiş,
eğitimsiz bir uyarlamasıdır.

Ölçüm zinciri
-------------
1. Yüz bölgesi (yoksa tam kare) kanonik bir boyuta getirilir — böylece "yüz
   genişliği başına keskinlik" ölçülür ve metrik çözünürlükten bağımsızlaşır.
2. `yuksek_frekans_orani`: Hann penceresi + 2B FFT; normalize yarıçapı
   f > 0.25 olan bandın genlik payı. Oran olduğu için kontrast ve parlaklıktan
   bağımsızdır (karanlık görüntüde bile geçerlidir).
3. `blok_degisim_katsayisi`: yüz bölgesi 4x4 bloğa bölünür, her blokta
   Laplacian varyansı hesaplanır, std/ortalama alınır. Gerçek yüzde YÜKSEK,
   düz baskı/ekranda DÜŞÜK.
4. `merkez_kenar_orani` ve ondan türeyen `duzlemsellik_gostergesi`
   (|ln(oran)|): düz yüzeyde 1'e (yani göstergesi 0'a) yapışır. Skoru
   sürüklemez, kanıt/teşhis amaçlıdır.

Skor, 2. ve 3. maddenin sigmoid'lerinin ağırlıklı ortalamasıdır. Kalibrasyon
gerçek bir portre fotoğrafı ve ondan türetilen bulanıklık/baskı/ekran
benzetimleri üzerinde yapılmıştır (aşağıdaki sabitlerin yorumlarına bakınız).

Uyarı: bulanıklık TEK BAŞINA saldırı kanıtı değildir — kamera odağı kaçmış ya
da özne hareket etmiş olabilir. Bu yüzden yönlü (hareket) bulanıklığı ayrıca
tespit edilir ve böyle bir durumda `confidence` yarıya indirilir.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, normalize01, sigmoid_esik
from ..types import SALDIRI_BASKI, AnalysisContext, ChannelResult

# --- frekans ölçümü --------------------------------------------------------
# Yüz bölgesi bu kenar uzunluğuna getirilerek ölçülür: metrik "yüz başına
# keskinlik" olur, 480p ile 4K aynı ölçekte karşılaştırılabilir. Bölge bundan
# küçükse BÜYÜTÜLMEZ (interpolasyon sahte yumuşaklık üretir, yanlış pozitif olur).
FFT_KANONIK_BOYUT = 256
FFT_MIN_BOYUT = 48  # bunun altında spektrum ölçümü anlamsız

# Normalize frekans kesimi: 1.0 = Nyquist. f>0.25 bandı, ikinci örneklemenin
# kestiği bölgedir; daha düşük kesim doğal düşük frekanslı yüz yapısına,
# daha yüksek kesim sensör gürültüsüne boğulur.
HF_KESIM_FREKANSI = 0.25

# Kalibrasyon (gerçek portre, yüz bölgesi): keskin gerçek = 0.57,
# sentetik keskin yüz = 0.65; blur s=1.5 -> 0.24, blur s=2 -> 0.16,
# baskı benzetimi -> 0.25-0.35, ekran çift örnekleme -> 0.31-0.42.
# Eşik iki kümenin ortasına, ekran benzetiminin üst ucuna konumlandırıldı.
HF_ESIK = 0.42
HF_KESKINLIK = 13.0  # 0.42 +/- 0.15 bandında 0.1 <-> 0.9 geçişi

# --- düzlemsellik ----------------------------------------------------------
COV_IZGARA = 4  # 4x4 = 16 blok: derinlik farkını görecek kadar iri,
# istatistiği bozmayacak kadar seyrek
# Kalibrasyon: gerçek portre yüzü = 0.82, sentetik 3B yüz = 1.71;
# baskı benzetimi (bulanık + düzgün gren) = 0.25-0.57, ekran = 0.65-0.72.
# Eşik gerçek yüzlerin alt sınırının altına konuldu; böylece düz aydınlatılmış
# gerçek yüzler yanlış pozitif üretmez.
COV_ESIK = 0.50
COV_KESKINLIK = 5.0

# Görev tanımı gereği: frekans kaybı 0.55, düzlemsellik 0.45 ağırlıklı.
# Frekans terimi daha kararlı ölçüldüğü için biraz daha ağır basar.
AGIRLIK_FREKANS = 0.55
AGIRLIK_DUZLEMSELLIK = 0.45

# --- güven düşürücü koşullar ----------------------------------------------
# Yapı tensörü anizotropisi: gerçek/odak-dışı yüzde 0.03-0.05, yatay hareket
# bulanıklığında 0.67 ölçüldü. 0.45 iki kümenin çok uzağında güvenli bir eşik.
ANIZOTROPI_ESIK = 0.45
# Spektrum bu kadar düzse görüntü gürültü baskınıdır (saf beyaz gürültü 0.94):
# keskinlik ölçümü sinyalden değil gürültüden okunuyordur.
GURULTU_BASKIN_HF = 0.85
MIN_YUZ_KENAR = 40.0  # bu kenarın altında ölçüm neredeyse anlamsız
IYI_YUZ_KENAR = 120.0  # bu kenardan itibaren tam güven
KARANLIK_ESIK = 18.0  # ortalama parlaklık (0-255)
PARLAMA_ESIK = 245.0
IYI_KONTRAST_STD = 22.0

# --- diğer -----------------------------------------------------------------
ORNEK_KARE = 5  # videoda medyan alınacak kare sayısı (hız/kararlılık dengesi)
YUZ_PAYI = 0.10  # yüz kutusuna eklenen kenar payı
ISI_IZGARA = 16  # ısı haritası blok çözünürlüğü
ISI_TABAN = 0.25  # skor düşükken ısı haritası sönük kalsın


def _blok_keskinlik(g: np.ndarray, n: int) -> np.ndarray:
    """Griyi n x n bloğa bölüp her blokta Laplacian varyansı döndürür."""
    h, w = g.shape[:2]
    yh, yw = (h // n) * n, (w // n) * n
    if yh < n or yw < n:
        return np.zeros((n, n), np.float32)
    lap = cv2.Laplacian(g[:yh, :yw].astype(np.float32), cv2.CV_32F, ksize=3)
    bloklar = lap.reshape(n, yh // n, n, yw // n)
    ort = bloklar.mean(axis=(1, 3))
    kare = (bloklar * bloklar).mean(axis=(1, 3))
    return np.maximum(kare - ort * ort, 0.0).astype(np.float32)


def _yuksek_frekans_orani(g: np.ndarray) -> float:
    """f > HF_KESIM_FREKANSI bandının toplam genlik içindeki payı (0..1)."""
    h, w = g.shape[:2]
    if min(h, w) < FFT_MIN_BOYUT:
        return float("nan")
    # Sadece KÜÇÜLTME yapılır; büyütmek sahte yumuşaklık üretirdi.
    n = FFT_KANONIK_BOYUT if min(h, w) >= FFT_KANONIK_BOYUT else min(h, w)
    k = cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    k -= float(k.mean())
    # Hann penceresi: kenar süreksizliğinin spektruma sahte yüksek frekans
    # (haç biçimli sızıntı) enjekte etmesini engeller.
    pencere = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    genlik = np.abs(np.fft.fftshift(np.fft.fft2(k * pencere)))
    eksen = (np.arange(n, dtype=np.float32) - n // 2) / (n / 2.0)
    yaricap = np.sqrt(eksen[:, None] ** 2 + eksen[None, :] ** 2)
    gecerli = yaricap > (2.0 / n)  # DC ve komşusu dışarıda
    toplam = float(genlik[gecerli].sum())
    if toplam <= 1e-9:
        return float("nan")
    return float(genlik[gecerli & (yaricap > HF_KESIM_FREKANSI)].sum() / toplam)


def _tenengrad(g: np.ndarray) -> float:
    """Sobel gradyan enerjisi ortalaması (klasik odak ölçütü)."""
    gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return float((gx * gx + gy * gy).mean())


def _anizotropi(g: np.ndarray) -> float:
    """
    Gradyan yapı tensörünün yönelim keskinliği: (l1-l2)/(l1+l2), 0..1.

    Hareket bulanıklığı enerjiyi tek yöne sıkıştırdığı için 1'e yaklaşır;
    optik odak kaybı yönden bağımsız olduğu için 0'a yakın kalır.
    """
    gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    jxx = float((gx * gx).mean())
    jyy = float((gy * gy).mean())
    jxy = float((gx * gy).mean())
    iz = jxx + jyy
    if iz <= 1e-9:
        return 0.0
    fark = float(np.sqrt(max((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0)))
    return float(np.clip(fark / iz, 0.0, 1.0))


def _merkez_kenar(bloklar: np.ndarray) -> float:
    """Merkez 2x2 bloğun kenar bloklarına keskinlik oranı."""
    n = bloklar.shape[0]
    a, b = n // 2 - 1, n // 2 + 1
    merkez = float(bloklar[a:b, a:b].mean())
    maske = np.ones((n, n), bool)
    maske[a:b, a:b] = False
    kenar = float(bloklar[maske].mean())
    if kenar <= 1e-9:
        return float("nan")
    return merkez / kenar


@kanal_kaydet
class SharpnessChannel(BaseChannel):
    """Odak/yüksek frekans kaybı ve yüzey düzlemselliği kanalı."""

    name = "keskinlik"
    requires_video = False
    default_weight = 0.9
    aciklama = (
        "Yeniden yakalamada yüksek frekans enerjisi kaybolur; düz yüzeyde "
        "keskinlik her yerde aynıdır, gerçek 3B yüzde ise değişkendir."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        birincil = ctx.primary
        kareler = self._ornek_kareler(ctx)

        hf_listesi: list[float] = []
        cov_listesi: list[float] = []
        mk_listesi: list[float] = []
        for kare in kareler:
            bolge = gri(kare.yuz_kirp(pay=YUZ_PAYI))
            hf = _yuksek_frekans_orani(bolge)
            if np.isfinite(hf):
                hf_listesi.append(hf)
            bloklar = _blok_keskinlik(bolge, COV_IZGARA)
            ortalama = float(bloklar.mean())
            if ortalama > 1e-9:
                cov_listesi.append(float(bloklar.std() / ortalama))
                oran = _merkez_kenar(bloklar)
                if np.isfinite(oran):
                    mk_listesi.append(oran)

        # Ölçüm hiç yapılamadıysa (aşırı küçük/sabit görüntü) dürüst davran.
        if not hf_listesi or not cov_listesi:
            return ChannelResult(
                name=self.name,
                attack_score=0.0,
                confidence=0.0,
                evidence=["Görüntü keskinlik ölçümü için fazla küçük veya tamamen düz."],
                metrics={"olculebilir_kare": 0.0, "kare_sayisi": float(len(kareler))},
                attack_hint=SALDIRI_BASKI,
            )

        # Medyan: tek bir bozuk kare (göz kırpma, ani hareket) sonucu kaydırmasın.
        hf_orani = float(np.median(hf_listesi))
        blok_degisim_katsayisi = float(np.median(cov_listesi))
        merkez_kenar_orani = float(np.median(mk_listesi)) if mk_listesi else float("nan")

        # --- birincil kare üzerinde tamamlayıcı ölçümler --------------------
        birincil_bolge = gri(birincil.yuz_kirp(pay=YUZ_PAYI))
        birincil_tam = gri(birincil.bgr)
        laplacian_var = float(cv2.Laplacian(birincil_bolge.astype(np.float32), cv2.CV_32F).var())
        laplacian_var_tam = float(cv2.Laplacian(birincil_tam.astype(np.float32), cv2.CV_32F).var())
        tenengrad = _tenengrad(birincil_bolge)
        hf_tam_kare = _yuksek_frekans_orani(birincil_tam)
        anizotropi = _anizotropi(birincil_bolge)
        parlaklik = float(birincil_bolge.mean())
        kontrast = float(birincil_bolge.std())
        yuz_kenar = float(min(birincil_bolge.shape[:2]))
        # Düz yüzeyde merkez/kenar oranı 1'e yapışır -> gösterge 0'a iner.
        duzlemsellik_gostergesi = (
            float(abs(np.log(max(merkez_kenar_orani, 1e-6)))) if np.isfinite(merkez_kenar_orani) else float("nan")
        )

        # --- skor ------------------------------------------------------------
        # sigmoid_esik artan değerde artar; bizde DÜŞÜK ölçüm saldırı demek,
        # bu yüzden ölçüm ve eşik birlikte negatiflenir (eşiğin anlamı korunur).
        alt_skor_frekans = sigmoid_esik(-hf_orani, -HF_ESIK, HF_KESKINLIK)
        alt_skor_duzlemsellik = sigmoid_esik(-blok_degisim_katsayisi, -COV_ESIK, COV_KESKINLIK)
        attack_score = AGIRLIK_FREKANS * alt_skor_frekans + AGIRLIK_DUZLEMSELLIK * alt_skor_duzlemsellik

        # --- güven ------------------------------------------------------------
        guven = 1.0
        notlar: list[str] = []
        if birincil.face_bbox is None:
            guven *= 0.75  # yüz bulunamadı, ölçüm tüm kare üzerinde
        # Çözünürlük: küçük yüzde yüksek frekans zaten örneklenememiştir.
        guven *= float(np.clip((yuz_kenar - MIN_YUZ_KENAR) / (IYI_YUZ_KENAR - MIN_YUZ_KENAR), 0.25, 1.0))
        # Karanlık / patlamış pozlama: gürültü ve kırpılma keskinliği bozar.
        if parlaklik < KARANLIK_ESIK or parlaklik > PARLAMA_ESIK:
            guven *= 0.45
            notlar.append(f"pozlama sorunlu (ortalama parlaklık {parlaklik:.0f})")
        guven *= float(np.clip(kontrast / IYI_KONTRAST_STD, 0.3, 1.0))
        # Gürültü baskın: spektrum düz, ölçüm sinyalden okunmuyor.
        if hf_orani > GURULTU_BASKIN_HF:
            guven *= 0.5
            notlar.append(f"spektrum düz (HF payı {hf_orani:.2f}), gürültü baskın")
        # Kareler arası tutarsızlık (video) güveni düşürür.
        if len(hf_listesi) >= 3:
            dagilim = float(np.std(hf_listesi))
            if dagilim > 0.08:
                guven *= 0.75
                notlar.append(f"kareler arası HF dağılımı yüksek (std {dagilim:.3f})")

        hareket_bulanikligi = anizotropi > ANIZOTROPI_ESIK and hf_orani < HF_ESIK
        if hareket_bulanikligi:
            # Yönlü bulanıklık: özne/kamera hareketi de olabilir. Bulanıklık tek
            # başına saldırı kanıtı değildir, bu yüzden güven tavanı 0.5'tir.
            guven = min(guven, 0.5)

        # --- kanıt -----------------------------------------------------------
        evidence: list[str] = []
        if alt_skor_frekans >= 0.5:
            evidence.append(
                f"Yüksek frekans payı {hf_orani:.2f} (eşik {HF_ESIK:.2f}); "
                f"yeniden örnekleme ile bant daralması ile uyumlu."
            )
        else:
            evidence.append(
                f"Yüksek frekans payı {hf_orani:.2f} (eşik {HF_ESIK:.2f}) yeterli; "
                f"Laplacian varyansı {laplacian_var:.0f}."
            )
        if alt_skor_duzlemsellik >= 0.5:
            evidence.append(
                f"Yüz üzerindeki 4x4 blok keskinliği neredeyse tekdüze "
                f"(değişim katsayısı {blok_degisim_katsayisi:.2f} < {COV_ESIK:.2f}): düzlemsel yüzey işareti."
            )
        else:
            evidence.append(
                f"Blok keskinliği doğal biçimde değişken (değişim katsayısı "
                f"{blok_degisim_katsayisi:.2f}), derinlik/3B doku ile uyumlu."
            )
        if hareket_bulanikligi:
            evidence.append(
                f"Bulanıklık yönlü (anizotropi {anizotropi:.2f}) — hareket bulanıklığı olabilir, "
                f"tek başına saldırı kanıtı değildir; güven düşürüldü."
            )
        elif notlar:
            evidence.append("Ölçüm koşulu zayıf: " + ", ".join(notlar) + ".")

        metrics = {
            "laplacian_var": laplacian_var,
            "laplacian_var_tam_kare": laplacian_var_tam,
            "tenengrad": tenengrad,
            "yuksek_frekans_orani": hf_orani,
            "yuksek_frekans_orani_tam_kare": hf_tam_kare,
            "blok_degisim_katsayisi": blok_degisim_katsayisi,
            "merkez_kenar_orani": merkez_kenar_orani,
            "duzlemsellik_gostergesi": duzlemsellik_gostergesi,
            "anizotropi": anizotropi,
            "hareket_bulanikligi": 1.0 if hareket_bulanikligi else 0.0,
            "alt_skor_frekans": alt_skor_frekans,
            "alt_skor_duzlemsellik": alt_skor_duzlemsellik,
            "yuz_kenar_piksel": yuz_kenar,
            "parlaklik_ort": parlaklik,
            "kontrast_std": kontrast,
            "kare_sayisi": float(len(kareler)),
        }

        return ChannelResult(
            name=self.name,
            attack_score=attack_score,
            confidence=guven,
            evidence=evidence,
            metrics=metrics,
            heatmap=self._isi_haritasi(birincil, attack_score),
            attack_hint=SALDIRI_BASKI,
        )

    # --- yardımcılar --------------------------------------------------------
    @staticmethod
    def _ornek_kareler(ctx: AnalysisContext) -> list:
        """Videodan eşit aralıklı en fazla ORNEK_KARE kare seçer."""
        if len(ctx.frames) <= 1:
            return [ctx.primary]
        adet = min(ORNEK_KARE, len(ctx.frames))
        idx = np.linspace(0, len(ctx.frames) - 1, adet).round().astype(int)
        return [ctx.frames[int(i)] for i in dict.fromkeys(idx.tolist())]

    @staticmethod
    def _isi_haritasi(kare, skor: float) -> np.ndarray | None:
        """
        Blok keskinlik haritasının TERSİ: keskinliğin düştüğü yerler sıcak.

        Yüz kutusu varsa yalnızca yüz bölgesi boyanır (kanalın iddiası yüzey
        hakkındadır, arka plan hakkında değil). Harita, kanalın kendi skoruyla
        ölçeklenir: gerçek yüzde sönük, saldırıda parlak görünür.
        """
        h, w = kare.bgr.shape[:2]
        bolge = kare.yuz_kirp(pay=YUZ_PAYI)
        g = gri(bolge)
        n = ISI_IZGARA
        while n > 4 and min(g.shape[:2]) // n < 4:
            n //= 2
        bloklar = _blok_keskinlik(g, n)
        if float(bloklar.max()) <= 1e-9:
            return None
        # Laplacian varyansı çok geniş dinamik aralıklıdır; log ile sıkıştır.
        ters = 1.0 - normalize01(np.log1p(bloklar))
        harita = np.zeros((h, w), np.float32)
        bh, bw = bolge.shape[:2]
        buyutulmus = cv2.resize(ters, (bw, bh), interpolation=cv2.INTER_CUBIC)
        buyutulmus = cv2.GaussianBlur(buyutulmus, (0, 0), max(bw, bh) / float(n) * 0.6)
        if kare.face_bbox is None:
            harita[:bh, :bw] = buyutulmus
        else:
            x, y, fw, fh = kare.face_bbox
            dx, dy = int(fw * YUZ_PAYI), int(fh * YUZ_PAYI)
            x0, y0 = max(0, x - dx), max(0, y - dy)
            harita[y0 : y0 + bh, x0 : x0 + bw] = buyutulmus[: h - y0, : w - x0]
        harita *= ISI_TABAN + (1.0 - ISI_TABAN) * float(np.clip(skor, 0.0, 1.0))
        return np.clip(harita, 0.0, 1.0).astype(np.float32)
