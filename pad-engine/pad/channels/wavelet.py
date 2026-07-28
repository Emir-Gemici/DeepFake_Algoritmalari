"""
Dalgacık (DWT) alt bant analizi kanalı — Haar, elle yazılmış, çok seviyeli.

Neden DWT (FFT varken)?
-----------------------
FFT bir görüntünün HANGİ frekansları içerdiğini söyler ama o frekansın NEREDE
oluştuğunu söylemez: taban fonksiyonları (karmaşık üstel) tüm düzleme yayılır.
Dalgacık dönüşümünün taban fonksiyonları ise hem frekansta hem KONUMDA
yereldir. Bu yüzden "yalnızca sol yanakta doku kaybı", "saç–alın sınırında
üretim artefaktı", "göz çevresi aşırı düzgün" gibi YEREL bozulmalar DWT ile
ölçülebilir ve doğrudan bir ısı haritasına çevrilebilir.

Matematik
---------
Tek seviye 2B ayrık Haar dönüşümü, ortonormal bir filtre çiftidir:
    alçak geçiren  h[n] = ( 1/√2,  1/√2 )
    yüksek geçiren g[n] = ( 1/√2, -1/√2 )
Önce satır yönünde (a+b)/√2 ve (a−b)/√2 ile ikili örnekleme, sonra sütun
yönünde aynısı uygulanır. Sonuç dört alt banttır:
    LL : genel yapı / düşük frekans (bir sonraki seviyenin girdisi)
    LH : satır yönünde alçak, sütun yönünde yüksek geçiren -> YATAY ayrıntılar
    HL : sütun yönünde alçak, satır yönünde yüksek geçiren -> DİKEY ayrıntılar
    HH : iki yönde de yüksek geçiren -> DİYAGONAL / en ince ayrıntılar
Dönüşüm ortonormal olduğu için Parseval korunumu tam sağlanır:
    Σ x² = Σ LL² + Σ LH² + Σ HL² + Σ HH²
(öz-testte bilinen bir 2x2 blokla ve rastgele dizilerle doğrulanır.)
Çok seviyeli ayrıştırma LL üzerinde aynı işlemi tekrarlayarak elde edilir
(burada 3 seviye).

Her alt bant b için ölçülenler:
    enerji    E_b = (1/N_b) Σ c_i²
    varyans   var(c)
    basıklık  kurt = E[(c-μ)^4]/σ^4
    entropi   katsayılar ±4σ aralığında 64 kutuya histogramlanır, Shannon
              entropisi log2(64)=6'ya bölünerek 0..1'e getirilir. ±4σ ile
              ölçeklendiği için kontrasttan bağımsız bir DAĞILIM BİÇİMİ
              ölçüsüdür (seyreklik göstergesi).

Saldırıyı neden ele verir?
--------------------------
Doğal bir sahnenin dalgacık detay katsayıları AĞIR KUYRUKLU (leptokurtik)
bir dağılım izler: düz bölgelerde sıfıra yakın, kenar/gözenek/kirpik gibi
yerlerde büyük katsayılar (Mallat, *A Wavelet Tour of Signal Processing*;
Simoncelli'nin doğal görüntü istatistikleri çalışmaları). Sunum saldırısı ve
üretici modeller bu istatistiği üç ayrı yerden bozar:
  1. Ekran/kağıttan yeniden yakalama iki optik alçak geçiren aşama demektir;
     seviye-1 detay enerjisi (en ince ölçek) çöker, LL'ye oranı düşer.
  2. Ölçek bozunumu: doğal görüntüde seviye-2 detay enerjisi seviye-1'in
     ~4-5 katıdır (1/f benzeri spektrum). Yeniden örnekleme / upsampling
     seviye-1'i orantısız sildiği için bu oran 10-14'e fırlar.
  3. Yön asimetrisi: LCD satır/sütun ızgarası veya tarama izi LH ile HL
     enerjilerini birbirinden ayırır; doğal yüzde ikisi neredeyse eşittir.
Ayrıca aşırı yumuşatma / üretici model çıktısı HH katsayılarını ya seyrek
kılıp basıklığı yukarı iter (bilateral/blur: 11-19) ya da Gauss'a (3'e)
yaklaştırır; iki taraflı sapma olarak ölçülür.

Mevcut kanallardan farkı (tekrar yok)
-------------------------------------
* `sikistirma` kanalı ELA, 8x8 JPEG blok ızgarası ve MEDYAN artığı ölçer —
  hepsi UZAMSAL/kodek tabanlıdır; burada tek bir JPEG/ELA ölçümü yoktur.
* `keskinlik` kanalı tek bir küresel FFT yüksek-frekans PAYI ve Laplacian
  varyansı bakar; burada frekans ÖLÇEK PİRAMİDİNE ayrılır ve ölçekler ARASI
  oran (seviye_bozunumu) ile ölçek İÇİ dağılım biçimi (basıklık/entropi)
  ölçülür — bunlar küresel HF payıyla ölçülemeyen büyüklüklerdir.
* `moire` kanalı Fourier tepe noktalarını arar; buradaki yön asimetrisi
  tepe değil BANT ENERJİSİ farkıdır ve moiré olmadan da (düz tarama izi)
  yanıt verir.
* Isı haritası yerel patch istatistiğinin MEDYAN'dan MAD ile normalize
  sapmasıdır; diğer kanallarınki küresel min-max normalizasyonudur.

Bağımlılık notu: PyWavelets (pywt) KULLANILMAZ; Haar dönüşümü aşağıda
numpy dilimlemesiyle vektörleştirilmiş olarak elle yazılmıştır.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, sigmoid_esik
from ..types import SALDIRI_DEEPFAKE, AnalysisContext, ChannelResult, Frame

# ---------------------------------------------------------------------------
# geometri / analiz ölçeği
# ---------------------------------------------------------------------------
YUZ_PAY = 0.10  # yüz kutusuna eklenen pay (görev tanımı)
# DWT ikili bölme yaptığı için analiz boyutu 2'nin kuvveti olmalı; aksi halde
# her seviyede tek kalan satır/sütun atılır ve alt bantlar kayar.
ANALIZ_BOYUTLARI = (256, 128, 64)
IDEAL_ANALIZ_BOYUT = 256
# ÖNEMLİ: bölge yalnızca KÜÇÜLTÜLÜR. Küçük bir yüzü 256'ya büyütmek seviye-1
# detay bandını ara değerlemeyle sahte biçimde boşaltır ve her görüntüyü
# "aşırı düzgün" gösterirdi (yanlış pozitif fabrikası).
MIN_BOLGE_PX = 64  # bunun altında tek seviye DWT bile anlamlı istatistik vermez

SEVIYE_SAYISI = 3  # 1 ve 2 skoru sürükler, 3 tanı amaçlı metriktir
ENTROPI_KUTU = 64  # log2(64) = 6 bit ile normalize edilir
ENTROPI_SIGMA_KIRPMA = 4.0  # histogram aralığı ±4σ -> ölçekten bağımsız biçim ölçüsü

# ---------------------------------------------------------------------------
# EŞİKLER — hepsi aşağıdaki ampirik ölçümle konuldu
# ---------------------------------------------------------------------------
# Ölçüm düzeni: yüz kutusu pay=0.10 ile kırpıldı, griye çevrildi, 256x256'ya
# INTER_AREA ile küçültüldü, ORTALAMA ÇIKARILDI (DC, LL enerjisini parlaklıkla
# şişirir; çıkarılmazsa oran ölçümü sahnenin ortalama parlaklığına bağlı olur).
# Veri: data/eval 24 gerçek + 24 saldırı + sentetik uç durumlar.

# (1) detay_enerji_orani = (E_LH1+E_HL1+E_HH1) / E_LL1
#     ERİŞİLEBİLİR ARALIK (ölçüldü): düz alan 0.0000 | ağır bulanık (σ=3) 0.0034
#     | 8x upsample 0.0036 | poster_baski 0.0044-0.0068 | ekran_replay
#     0.0079-0.0116 | GERÇEK yüz 0.0227-0.0335 | düşük kalite JPEG 0.0229-0.0305
#     | gürültü eklenmiş gerçek 0.0322 | SAF BEYAZ GÜRÜLTÜ 3.02 (teorik üst uç:
#     beyaz gürültüde dört alt bant eşit enerjilidir -> oran 3).
#     Metrik çarpımsal davrandığı için sigmoid'e log10 ile girer. Eşik, gerçek
#     tabanı (0.0227) ile ekran_replay tavanı (0.0116) arasının GEOMETRİK
#     ortasıdır: √(0.0227*0.0116) ≈ 0.0162.
ESIK_DETAY_ORANI = 0.0162
LOG_ESIK_DETAY = -1.79  # log10(0.0162)
KESKINLIK_DETAY = 7.0  # log10 ekseninde ±0.25 (yani 1.8 kat) -> 0.15 <-> 0.85

# (2) seviye_bozunumu = E_detay(seviye2) / E_detay(seviye1)
#     ERİŞİLEBİLİR ARALIK (ölçüldü): saf gürültü 0.99 (ölçekler arası enerji
#     eşit) | GERÇEK yüz 4.35-5.72 | düşük kalite JPEG 4.28-5.50 |
#     ekran_replay 6.58-9.66 | 4x upsample 10.85 | poster_baski 11.6-13.6 |
#     σ=3 bulanık 13.9 | 8x upsample 13.96 (pratik üst uç ~14).
#     Eşik gerçek tavanı (5.72) ile replay tabanı (6.58) arasına konuldu.
ESIK_SEVIYE_BOZUNUM = 6.20
KESKINLIK_SEVIYE_BOZUNUM = 1.1  # ±1.5 birim -> 0.16 <-> 0.84

# (3) ent_hh1 — seviye-1 HH entropisi (0..1)
#     ERİŞİLEBİLİR ARALIK (ölçüldü): düz alan 0.00 | σ=3 bulanık 0.34 |
#     8x upsample 0.34 | poster_baski 0.42-0.53 | ekran_replay 0.54-0.57 |
#     bilateral 0.60 | düşük kalite JPEG 0.68-0.74 | GERÇEK yüz 0.751-0.786 |
#     SAF GAUSS GÜRÜLTÜ 0.840 (üst uç: Gauss dağılımının 64 kutulu entropisi).
#     Eşik JPEG bandının hemen üstüne, gerçek tabanının (0.751) altına konuldu.
ESIK_ENT_HH1 = 0.680
KESKINLIK_ENT_HH1 = 18.0

# (4) kurt_hh1 iki taraflı sapma:
#     sapma = max(0, ln(kurt/UST)) + max(0, ln(ALT/kurt))
#     ERİŞİLEBİLİR ARALIK — kurt_hh1 (ölçüldü): saf gürültü 2.99 (Gauss=3) |
#     GERÇEK yüz 6.44-9.28 | düşük kalite JPEG 6.76-9.72 | ekran_replay
#     7.53-10.82 | σ=3 bulanık 11.38 | 8x upsample 11.80 | poster_baski
#     10.23-12.46 | bilateral filtre 16.71 (aşırı düzgünleştirmenin uç örneği).
#     Doğal bant [4.5, 10.0] seçildi (gerçek ölçümlerin tamamını içerir,
#     Gauss'a çökmeyi de aşırı seyrekleşmeyi de dışarıda bırakır).
#     SAPMA ölçümleri: gerçek 0.00 | replay 0.00-0.08 | poster 0.02-0.22 |
#     bulanık 0.13 | bilateral 0.51 | saf gürültü 0.41.
#     Eşik bu 0..0.5 aralığının ortasına konuldu.
KURT_DOGAL_ALT = 4.5
KURT_DOGAL_UST = 10.0
ESIK_KURT_SAPMA = 0.20
KESKINLIK_KURT_SAPMA = 9.0
KURT_SAPMA_TAVAN = 1.5  # dejenere bölgelerde sapmanın patlamasını engeller

# (5) yon_asimetrisi = |E_LH1 − E_HL1| / (E_LH1 + E_HL1)
#     ERİŞİLEBİLİR ARALIK (ölçüldü): GERÇEK yüz 0.002-0.060 | poster_baski
#     0.004-0.029 | ekran_replay 0.003-0.202 | gerçeğe bindirilmiş satır izi
#     (her 3. satır %12 karartma) 0.081 | SAF ÇİZGİ IZGARASI 1.000 (üst uç).
#     Doğal yüzde iki yön dengelidir; eşik doğal bandın (≤0.06) belirgin
#     üstüne, ancak ızgara uç değerine (1.0) göre orta banda konuldu.
ESIK_YON_ASIMETRI = 0.22
KESKINLIK_YON_ASIMETRI = 14.0

# --- füzyon ağırlıkları (toplam 1.0) ---------------------------------------
# Ölçülen ayrıştırma gücüne göre: detay enerjisi ve ölçek bozunumu gerçek ile
# yeniden yakalamayı tek başına ayırıyor; entropi onları doğruluyor; basıklık
# ve yön asimetrisi uzmanlaşmış (nadir ateşlenen) kanıtlar olduğu için hafif.
AGIRLIKLAR = {
    "detay": 0.32,
    "seviye": 0.26,
    "entropi": 0.20,
    "kurtosis": 0.14,
    "yon": 0.08,
}

# ---------------------------------------------------------------------------
# güven parametreleri
# ---------------------------------------------------------------------------
GUVEN_YUZ_VAR = 0.92
GUVEN_YUZ_YOK = 0.50  # merkez kare üzerinden ölçüm: arka plan istatistiği karışır
IDEAL_BOLGE_PX = 96.0  # görev tanımı: bölge < 96px ise güven düşer
MIN_BOLGE_ORAN = 0.30  # çözünürlük çarpanının alt sınırı
IYI_KONTRAST = 30.0  # analiz bölgesinin gri std'si (0-255)
KARANLIK_ORT = 30.0  # ortalama parlaklık bunun altındaysa kuantalama detayı yer
KARANLIK_CARPAN = 0.45
# Ölçüldü: g000 %12 parlaklığa indirildiğinde ent_hh1 0.77 -> 0.42'ye düşüyor,
# yani karanlık tek başına saldırı görüntüsü taklit ediyor. Bu yüzden güven
# düşürmek şart.

# ---------------------------------------------------------------------------
# ısı haritası parametreleri
# ---------------------------------------------------------------------------
ISI_PATCH = 32  # görüntü uzayında patch kenarı
ISI_ADIM = 16  # örtüşmeli adım (patch'in yarısı)
ISI_MIN_IZGARA = 3  # bundan küçük ızgarada medyan/MAD istatistiği anlamsız
ISI_Z_DOYUM = 4.0  # robust z bu değerde 1.0'a doyar (MAD ölçeğinde 4σ)
ISI_AGIRLIK_ENERJI = 0.60
ISI_AGIRLIK_KURT = 0.40

_SQRT2 = float(np.sqrt(2.0))


# ---------------------------------------------------------------------------
# Haar DWT — elle, vektörleştirilmiş (pywt yok)
# ---------------------------------------------------------------------------
def haar_tek_seviye(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tek seviye 2B ortonormal Haar dönüşümü.

    Girdi (H, W) float; tek kalan satır/sütun atılır. Çıktı (LL, LH, HL, HH),
    her biri (H//2, W//2).

    Satır yönünde:  L = (a+b)/√2 , H = (a−b)/√2   (a, b komşu sütun çifti)
    Sütun yönünde:  aynı çekirdek L ve H üzerine uygulanır.
    Ortonormal olduğundan Parseval korunur: Σx² = ΣLL²+ΣLH²+ΣHL²+ΣHH².
    """
    x = np.asarray(x, dtype=np.float64)
    h, w = x.shape[:2]
    x = x[: h - (h % 2), : w - (w % 2)]  # tek satır/sütunu at
    sol, sag = x[:, 0::2], x[:, 1::2]
    alcak = (sol + sag) / _SQRT2  # satır yönü alçak geçiren
    yuksek = (sol - sag) / _SQRT2  # satır yönü yüksek geçiren
    ll = (alcak[0::2, :] + alcak[1::2, :]) / _SQRT2
    lh = (alcak[0::2, :] - alcak[1::2, :]) / _SQRT2  # yatay ayrıntılar
    hl = (yuksek[0::2, :] + yuksek[1::2, :]) / _SQRT2  # dikey ayrıntılar
    hh = (yuksek[0::2, :] - yuksek[1::2, :]) / _SQRT2  # diyagonal ayrıntılar
    return ll, lh, hl, hh


def haar_coklu_seviye(x: np.ndarray, seviye: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """LL üzerinde tekrarlayarak `seviye` adet (LL, LH, HL, HH) dörtlüsü üretir."""
    sonuc: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    guncel = np.asarray(x, dtype=np.float64)
    for _ in range(seviye):
        if min(guncel.shape[:2]) < 2:
            break
        ll, lh, hl, hh = haar_tek_seviye(guncel)
        sonuc.append((ll, lh, hl, hh))
        guncel = ll
    return sonuc


# ---------------------------------------------------------------------------
# alt bant istatistikleri
# ---------------------------------------------------------------------------
def _enerji(c: np.ndarray) -> float:
    """E_b = (1/N_b) Σ c_i²  (kartın tanımı)."""
    return float(np.mean(c * c))


def _kurtosis(c: np.ndarray) -> float:
    """E[(c−μ)^4]/σ^4. Sabit bantta tanımsızdır -> NaN döner."""
    x = c.ravel()
    ort = float(x.mean())
    std = float(x.std())
    if std < 1e-6:
        return float("nan")
    z = (x - ort) / std
    return float(np.mean(z**4))


def _entropi01(c: np.ndarray) -> float:
    """
    Katsayı dağılımının Shannon entropisi, log2(64)'e bölünmüş (0..1).

    Histogram aralığı ±4σ olduğu için ölçüm KONTRASTTAN bağımsızdır ve saf
    dağılım biçimini (seyreklik) ölçer: seyrek/ağır kuyruklu -> düşük entropi.
    """
    x = c.ravel()
    std = float(x.std())
    if std < 1e-6:
        return 0.0
    lim = ENTROPI_SIGMA_KIRPMA * std
    sayim, _ = np.histogram(np.clip(x, -lim, lim), bins=ENTROPI_KUTU, range=(-lim, lim))
    p = sayim.astype(np.float64)
    toplam = float(p.sum())
    if toplam <= 0.0:
        return 0.0
    p = p[p > 0] / toplam
    return float(-(p * np.log2(p)).sum() / np.log2(ENTROPI_KUTU))


def _kurt_sapmasi(kurt: float) -> float:
    """
    Basıklığın doğal banttan iki taraflı logaritmik sapması.

    Doğal görüntü detay katsayıları ağır kuyrukludur (kurt ~5-10 ölçüldü).
    Aşırı yumuşatma katsayıları seyrekleştirip basıklığı yukarı iter; sentetik
    Gauss gürültüsü / bazı üretici çıktılar ise 3'e çeker. Her iki yön de
    anormaldir, bu yüzden sapma iki taraflı ölçülür.
    """
    if not np.isfinite(kurt) or kurt <= 0.0:
        return 0.0  # dejenere bant: kanıt üretme (güven zaten düşecek)
    sapma = 0.0
    if kurt > KURT_DOGAL_UST:
        sapma = float(np.log(kurt / KURT_DOGAL_UST))
    elif kurt < KURT_DOGAL_ALT:
        sapma = float(np.log(KURT_DOGAL_ALT / kurt))
    return float(min(sapma, KURT_SAPMA_TAVAN))


# ---------------------------------------------------------------------------
# bölge seçimi ve hazırlık
# ---------------------------------------------------------------------------
def _analiz_dikdortgeni(kare: Frame, pay: float) -> tuple[int, int, int, int]:
    """
    Analiz bölgesi: yüz kutusu (payla) varsa o, yoksa MERKEZ KARE.

    `Frame.yuz_kirp` ile birebir aynı geometriyi üretir, böylece ısı haritası
    tam kareye doğru konumda yerleştirilir.
    """
    if kare.face_bbox is not None:
        x, y, w, h = kare.face_bbox
        dx, dy = int(w * pay), int(h * pay)
        x0 = max(0, x - dx)
        y0 = max(0, y - dy)
        x1 = min(kare.genislik, x + w + dx)
        y1 = min(kare.yukseklik, y + h + dy)
        if x1 > x0 and y1 > y0:
            return x0, y0, x1 - x0, y1 - y0
    k = min(kare.yukseklik, kare.genislik)
    return (kare.genislik - k) // 2, (kare.yukseklik - k) // 2, k, k


def _analiz_boyutu(kucuk_kenar: int) -> int:
    """min(kenar) değerini AŞMAYAN en büyük izinli 2'nin kuvveti."""
    for n in ANALIZ_BOYUTLARI:
        if kucuk_kenar >= n:
            return n
    return 0


# ---------------------------------------------------------------------------
# ısı haritası
# ---------------------------------------------------------------------------
def _robust_z(x: np.ndarray) -> np.ndarray:
    """|x − medyan| / (1.4826·MAD) — aykırı değere dayanıklı standart sapma."""
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    olcek = 1.4826 * mad
    if olcek < 1e-9:
        return np.zeros_like(x, dtype=np.float64)
    return np.abs(x - med) / olcek


def _isi_haritasi(hh1: np.ndarray, kare: Frame, dikdortgen: tuple[int, int, int, int]) -> np.ndarray | None:
    """
    Yerel dalgacık anormalliği haritası (kartın istediği çıktı).

    Görüntü 32x32'lik, 16 adımla ÖRTÜŞEN patch'lere bölünür (seviye-1 HH
    bandında bu 16x16 pencere / 8 adıma karşılık gelir). Her patch için
    HH enerjisi (log10) ve basıklık hesaplanır; her ikisinin TÜM patch'lerin
    MEDYANINDAN MAD ile normalize edilmiş sapması alınır. Yüksek sapma =
    komşularından istatistiksel olarak kopmuş bölge: yalnızca yanakta silinmiş
    doku, göz çevresinde aşırı düzgünlük, saç–yüz sınırında üretim artefaktı,
    yerel kopyala-yapıştır. Küresel min-max yerine medyan/MAD kullanılması,
    tek bir aykırı patch'in tüm haritayı sönükleştirmesini engeller.
    """
    pen = ISI_PATCH // 2  # HH bandı yarı çözünürlüktedir
    adim = ISI_ADIM // 2
    if min(hh1.shape[:2]) < pen:
        return None
    pencereler = sliding_window_view(hh1, (pen, pen))[::adim, ::adim]
    if pencereler.shape[0] < ISI_MIN_IZGARA or pencereler.shape[1] < ISI_MIN_IZGARA:
        return None

    enerji = (pencereler**2).mean(axis=(2, 3))
    log_enerji = np.log10(enerji + 1e-6)

    ort = pencereler.mean(axis=(2, 3), keepdims=True)
    std = pencereler.std(axis=(2, 3))
    guvenli = np.maximum(std, 1e-6)
    kurt = ((pencereler - ort) ** 4).mean(axis=(2, 3)) / (guvenli**4)
    kurt = np.where(std < 1e-4, 3.0, kurt)  # dejenere patch -> Gauss varsayımı

    z = ISI_AGIRLIK_ENERJI * _robust_z(log_enerji) + ISI_AGIRLIK_KURT * _robust_z(kurt)
    izgara = np.clip(z / ISI_Z_DOYUM, 0.0, 1.0).astype(np.float32)

    x0, y0, w, h = dikdortgen
    buyuk = cv2.resize(izgara, (w, h), interpolation=cv2.INTER_CUBIC)
    sigma = max(1.0, min(w, h) / float(max(izgara.shape)) * 0.7)
    buyuk = cv2.GaussianBlur(buyuk, (0, 0), sigma)
    tam = np.zeros((kare.yukseklik, kare.genislik), dtype=np.float32)
    tam[y0 : y0 + h, x0 : x0 + w] = np.clip(buyuk, 0.0, 1.0)
    return tam


# ---------------------------------------------------------------------------
# kanal
# ---------------------------------------------------------------------------
@kanal_kaydet
class WaveletChannel(BaseChannel):
    """Çok seviyeli Haar DWT alt bant istatistikleri ile üretim/yeniden yakalama tespiti."""

    name = "wavelet"
    requires_video = False
    default_weight = 1.2
    aciklama = (
        "Elle yazılmış çok seviyeli Haar DWT ile LL/LH/HL/HH alt bantlarının "
        "enerji, basıklık ve entropi istatistiklerini ölçer; ölçekler arası "
        "bozunumu ve yerel doku anormalliklerini ısı haritasına çevirir."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        yuz_var = kare.face_bbox is not None
        x0, y0, bw, bh = _analiz_dikdortgeni(kare, YUZ_PAY)
        bolge = kare.bgr[y0 : y0 + bh, x0 : x0 + bw]
        kucuk_kenar = int(min(bh, bw))
        n = _analiz_boyutu(kucuk_kenar)

        if n < MIN_BOLGE_PX:
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                attack_hint=SALDIRI_DEEPFAKE,
                error=f"analiz bölgesi çok küçük ({kucuk_kenar}px, en az {MIN_BOLGE_PX}px gerekli)",
                metrics={"bolge_kenar_px": float(kucuk_kenar), "analiz_boyut": float(n)},
            )

        # Sadece KÜÇÜLTME (INTER_AREA): büyütmek seviye-1 bandını yapay olarak
        # boşaltır ve her görüntüyü saldırı gibi gösterirdi.
        g = cv2.resize(gri(bolge), (n, n), interpolation=cv2.INTER_AREA).astype(np.float64)
        parlaklik = float(g.mean())
        kontrast = float(g.std())
        # DC bileşeni çıkarılır: aksi halde E_LL ≈ 4·ortalama² olur ve
        # detay/LL oranı sahnenin parlaklığına bağlı hale gelir.
        g = g - parlaklik

        # --- çok seviyeli ayrıştırma ---------------------------------------
        seviyeler = haar_coklu_seviye(g, SEVIYE_SAYISI)
        metrics: dict[str, float] = {}
        detay_enerji: list[float] = []
        for i, (ll, lh, hl, hh) in enumerate(seviyeler, start=1):
            for etiket, c in (("ll", ll), ("lh", lh), ("hl", hl), ("hh", hh)):
                ad = f"{etiket}{i}"
                metrics[f"e_{ad}"] = _enerji(c)
                metrics[f"var_{ad}"] = float(c.var())
                metrics[f"kurt_{ad}"] = _kurtosis(c)
                metrics[f"ent_{ad}"] = _entropi01(c)
            detay_enerji.append(metrics[f"e_lh{i}"] + metrics[f"e_hl{i}"] + metrics[f"e_hh{i}"])

        e_ll1 = metrics["e_ll1"]
        e_lh1, e_hl1 = metrics["e_lh1"], metrics["e_hl1"]
        d1 = detay_enerji[0]
        d2 = detay_enerji[1] if len(detay_enerji) > 1 else float("nan")

        # --- ayırt edici oranlar -------------------------------------------
        detay_enerji_orani = d1 / max(e_ll1, 1e-12)
        yon_asimetrisi = abs(e_lh1 - e_hl1) / max(e_lh1 + e_hl1, 1e-12)
        seviye_bozunumu = d2 / max(d1, 1e-12) if np.isfinite(d2) else float("nan")
        hh_kurtosis = metrics["kurt_hh1"]
        kurt_sapma = _kurt_sapmasi(hh_kurtosis)
        ent_hh1 = metrics["ent_hh1"]

        # --- alt skorlar ----------------------------------------------------
        # Detay oranı ve entropide DÜŞÜK değer saldırı lehinedir; sigmoid artan
        # olduğu için ölçüm ve eşik birlikte negatiflenir (eşiğin anlamı korunur).
        log_detay = float(np.log10(max(detay_enerji_orani, 1e-9)))
        skor_detay = sigmoid_esik(-log_detay, -LOG_ESIK_DETAY, KESKINLIK_DETAY)
        skor_entropi = sigmoid_esik(-ent_hh1, -ESIK_ENT_HH1, KESKINLIK_ENT_HH1)
        skor_seviye = (
            sigmoid_esik(seviye_bozunumu, ESIK_SEVIYE_BOZUNUM, KESKINLIK_SEVIYE_BOZUNUM)
            if np.isfinite(seviye_bozunumu)
            else 0.0
        )
        skor_kurtosis = sigmoid_esik(kurt_sapma, ESIK_KURT_SAPMA, KESKINLIK_KURT_SAPMA)
        skor_yon = sigmoid_esik(yon_asimetrisi, ESIK_YON_ASIMETRI, KESKINLIK_YON_ASIMETRI)

        skor = (
            AGIRLIKLAR["detay"] * skor_detay
            + AGIRLIKLAR["seviye"] * skor_seviye
            + AGIRLIKLAR["entropi"] * skor_entropi
            + AGIRLIKLAR["kurtosis"] * skor_kurtosis
            + AGIRLIKLAR["yon"] * skor_yon
        )

        # --- güven ----------------------------------------------------------
        notlar: list[str] = []
        guven = GUVEN_YUZ_VAR if yuz_var else GUVEN_YUZ_YOK
        if not yuz_var:
            notlar.append("yüz kutusu yok, merkez kare ölçüldü")
        guven *= float(np.clip(kucuk_kenar / IDEAL_BOLGE_PX, MIN_BOLGE_ORAN, 1.0))
        if kucuk_kenar < IDEAL_BOLGE_PX:
            notlar.append(f"bölge küçük ({kucuk_kenar}px < {IDEAL_BOLGE_PX:.0f}px)")
        # 256'nın altındaki analiz ölçeğinde en ince oktav hiç örneklenmemiştir.
        guven *= float(np.clip(n / float(IDEAL_ANALIZ_BOYUT), 0.5, 1.0))
        # Kontrast: düşük kontrastta katsayılar kuantalama tabanına oturur ve
        # entropi/basıklık sahte biçimde "saldırı" tarafına kayar (ölçüldü).
        guven *= float(np.clip(kontrast / IYI_KONTRAST, 0.0, 1.0))
        if kontrast < IYI_KONTRAST:
            notlar.append(f"kontrast düşük (gri std {kontrast:.1f})")
        if parlaklik < KARANLIK_ORT:
            guven *= KARANLIK_CARPAN
            notlar.append(f"karanlık kare (ortalama parlaklık {parlaklik:.0f})")

        # --- ısı haritası ---------------------------------------------------
        isi = _isi_haritasi(seviyeler[0][3], kare, (x0, y0, bw, bh)) if seviyeler else None

        # --- kanıt ----------------------------------------------------------
        kanit: list[str] = []
        if skor_detay >= 0.5 or skor_entropi >= 0.5:
            kanit.append(
                f"Seviye-1 detay/LL enerji oranı {detay_enerji_orani:.4f} "
                f"(doğal yüzde ölçülen ~0.023-0.034, eşik {ESIK_DETAY_ORANI:.4f}); "
                f"HH entropisi {ent_hh1:.3f}, basıklık {hh_kurtosis:.1f} — ince doku silinmiş."
            )
        else:
            kanit.append(
                f"Detay/LL enerji oranı {detay_enerji_orani:.4f} ve HH entropisi {ent_hh1:.3f} "
                f"doğal aralıkta; HH basıklığı {hh_kurtosis:.1f} ağır kuyruklu doku ile uyumlu."
            )
        if skor_seviye >= 0.5:
            kanit.append(
                f"Ölçek bozunumu: seviye-2/seviye-1 detay enerjisi {seviye_bozunumu:.1f} "
                f"(gerçek yüzlerde 4.3-5.7 ölçüldü, eşik {ESIK_SEVIYE_BOZUNUM:.1f}) — "
                "en ince oktav orantısız silinmiş, yeniden örnekleme/upsampling izi."
            )
        elif np.isfinite(seviye_bozunumu):
            kanit.append(
                f"Ölçek piramidi tutarlı: seviye-2/seviye-1 detay oranı {seviye_bozunumu:.1f} "
                f"(eşik {ESIK_SEVIYE_BOZUNUM:.1f})."
            )
        if skor_yon >= 0.5:
            kanit.append(
                f"Yön asimetrisi {yon_asimetrisi:.3f} (doğal ≤0.06): LH-HL enerji dengesi "
                "bozuk, ekran satır/sütun ızgarası veya tarama izi ile uyumlu."
            )
        elif notlar:
            kanit.append("Ölçüm koşulu zayıf: " + ", ".join(notlar) + "; güven düşürüldü.")

        metrics.update(
            {
                "detay_enerji_orani": detay_enerji_orani,
                "log10_detay_enerji_orani": log_detay,
                "hh_kurtosis": hh_kurtosis,
                "hh_kurtosis_sapmasi": kurt_sapma,
                "yon_asimetrisi": yon_asimetrisi,
                "seviye_bozunumu": seviye_bozunumu,
                "detay_enerji_s1": d1,
                "detay_enerji_s2": d2,
                "skor_detay": skor_detay,
                "skor_seviye": skor_seviye,
                "skor_entropi": skor_entropi,
                "skor_kurtosis": skor_kurtosis,
                "skor_yon": skor_yon,
                "analiz_boyut": float(n),
                "bolge_kenar_px": float(kucuk_kenar),
                "seviye_sayisi": float(len(seviyeler)),
                "parlaklik_ort": parlaklik,
                "kontrast_std": kontrast,
                "yuz_bulundu": float(yuz_var),
                "isi_max": float(isi.max()) if isi is not None else float("nan"),
            }
        )

        return ChannelResult(
            name=self.name,
            attack_score=skor,
            confidence=guven,
            evidence=kanit[:3],
            metrics=metrics,
            heatmap=isi,
            attack_hint=SALDIRI_DEEPFAKE,
        )
