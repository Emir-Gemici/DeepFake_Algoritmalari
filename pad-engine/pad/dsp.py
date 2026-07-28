"""
Deepfake süzgeci için ortak sinyal işleme yardımcıları.

Bu modül, `pad/channels/` altındaki üretim-artefaktı kanallarının paylaştığı
matematiği tek yerde toplar. Mevcut kanallar (moire, wavelet, residual,
dct_jpeg) kendi yardımcılarını korur — burada onların kodu KOPYALANMAZ,
yalnızca deepfake kanallarının ortak ihtiyaçları karşılanır.

Tasarımın tek kritik kuralı
---------------------------
**Yeniden ölçekleme yasak.** Bu modülü kullanan kanallar tam olarak yeniden
örnekleme (resampling) artefaktlarını ölçer: bir görüntüyü analiz için
büyütmek ya da küçültmek, aradığımız izin ta kendisini ÜRETİR (büyütme) ya da
SİLER (küçültme). Bu yüzden analiz bölgesi `karesel_kirp` ile yalnızca
KIRPILIR; ölçek hiç değişmez. Bölge küçükse frekans çözünürlüğü düşer ve
kanal güvenini düşürür — sahte bir ölçüm üretmez.

(Karşılaştırma: `moire.py` bölgeyi 512'ye ölçekler. Orada bu doğrudur, çünkü
o kanal moiré vuru frekansını arar ve vuru periyodu kaynak ölçeğine göre
raporlanır; burada ise ilgilendiğimiz frekanslar ÖRNEKLEME IZGARASINA —
piksel ızgarasının kendisine — kilitlidir ve ölçek değişimiyle kayar.)
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

# Analiz penceresi için izinli kenar uzunlukları (2'nin kuvvetleri).
# 512: 1/512 = 0.002 çevrim/piksel frekans adımı — 1/8'lik JPEG tarağı ile
# 1/4'lük dyadik ızgarayı rahatlıkla ayırır. 128 alt sınırı: bunun altında
# radyal profil bantları 10'dan az örnek alır ve z değerleri gürültüye boğulur.
KIRPMA_BOYUTLARI: tuple[int, ...] = (512, 256, 128)
MIN_KIRPMA = 128


def en_buyuk_ikinin_kuvveti(kenar: int) -> int:
    """`kenar` değerini AŞMAYAN en büyük izinli kare pencere boyutu (yoksa 0)."""
    for n in KIRPMA_BOYUTLARI:
        if kenar >= n:
            return n
    return 0


def karesel_kirp(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    pay: float = 0.15,
) -> tuple[np.ndarray, int, int, int]:
    """
    Analiz penceresini ÖLÇEK DEĞİŞTİRMEDEN kırpar.

    Yüz kutusu varsa onun (payla genişletilmiş) merkezine, yoksa karenin
    merkezine oturan en büyük izinli kare pencere alınır.

    Dönüş: (pencere, x0, y0, n) — n=0 ise görüntü analiz için çok küçüktür.
    `x0, y0` pencerenin tam kare içindeki sol-üst köşesidir (ısı haritası
    yerleştirmesi için gerekir).
    """
    H, W = bgr.shape[:2]
    if bbox is not None:
        x, y, w, h = bbox
        dx, dy = int(w * pay), int(h * pay)
        bx0, by0 = max(0, x - dx), max(0, y - dy)
        bx1, by1 = min(W, x + w + dx), min(H, y + h + dy)
        if bx1 - bx0 < 8 or by1 - by0 < 8:  # bozuk kutu: tam kareye düş
            bx0, by0, bx1, by1 = 0, 0, W, H
    else:
        bx0, by0, bx1, by1 = 0, 0, W, H

    n = en_buyuk_ikinin_kuvveti(min(bx1 - bx0, by1 - by0))
    if n < MIN_KIRPMA:
        # Yüz kutusu küçük olabilir ama tam kare yetebilir: pencereyi kutunun
        # MERKEZİNE oturt, sınırları tam kareden ödünç al.
        n = en_buyuk_ikinin_kuvveti(min(H, W))
        if n < MIN_KIRPMA:
            return bgr[0:0, 0:0], 0, 0, 0

    cx = (bx0 + bx1) // 2
    cy = (by0 + by1) // 2
    x0 = int(np.clip(cx - n // 2, 0, max(0, W - n)))
    y0 = int(np.clip(cy - n // 2, 0, max(0, H - n)))
    return bgr[y0 : y0 + n, x0 : x0 + n], x0, y0, n


@lru_cache(maxsize=4)
def hann2d(n: int) -> np.ndarray:
    """
    Ayrılabilir 2B Hann penceresi.

    Kenar süreksizliği FFT'de eksenler boyunca güçlü bir "artı" işareti
    üretir; bu sahte enerji tam olarak ölçtüğümüz eksen üstü ızgara
    noktalarına (0, k/4) düşerdi. Pencereleme bunu bastırır.
    """
    w = np.hanning(n).astype(np.float32)
    return np.outer(w, w)


@lru_cache(maxsize=4)
def frekans_ekseni(n: int) -> np.ndarray:
    """fftshift sonrası eksen frekansları: -0.5 .. +0.5 çevrim/piksel."""
    return np.fft.fftshift(np.fft.fftfreq(n)).astype(np.float32)


@lru_cache(maxsize=4)
def radyal_frekans(n: int) -> np.ndarray:
    """Her spektrum pikselinin merkeze uzaklığı (çevrim/piksel)."""
    e = frekans_ekseni(n)
    return np.hypot(e[:, None], e[None, :]).astype(np.float32)


def log_guc_spektrumu(pencere: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pencerelenmiş 2B FFT.

    Dönüş: (fftshift'li karmaşık spektrum, log10(1+|F|²) güç spektrumu).
    Ortalama çıkarılır: DC bileşeni radyal profili ve z ölçeğini bozar.
    """
    g = pencere.astype(np.float32)
    g = g - float(g.mean())
    n = g.shape[0]
    F = np.fft.fftshift(np.fft.fft2(g * hann2d(n)))
    guc = np.log10(1.0 + (np.abs(F).astype(np.float64) ** 2)).astype(np.float32)
    return F, guc


def radyal_profil(guc: np.ndarray, bant_sayisi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Azimutal (radyal) ortalama güç profili.

    Dönüş: (bant_merkez_frekanslari, profil, her_pikselin_bant_indeksi).
    Bant genişliği 0.5/bant_sayisi'dir; indeks dizisi beyazlatmada yeniden
    kullanılır (aynı bincount'u iki kez hesaplamamak için).
    """
    n = guc.shape[0]
    f_rad = radyal_frekans(n)
    indeks = np.clip((f_rad / 0.5 * bant_sayisi).astype(np.int32), 0, bant_sayisi - 1)
    duz = indeks.ravel()
    toplam = np.bincount(duz, weights=guc.ravel().astype(np.float64), minlength=bant_sayisi)
    adet = np.bincount(duz, minlength=bant_sayisi).astype(np.float64)
    profil = (toplam / np.maximum(adet, 1.0)).astype(np.float64)
    merkez = (np.arange(bant_sayisi, dtype=np.float64) + 0.5) * (0.5 / bant_sayisi)
    return merkez, profil, indeks


def beyazlat(guc: np.ndarray, bant_sayisi: int, yumusatma_sigma: float = 1.0) -> np.ndarray:
    """
    Radyal ortalama profili çıkararak spektrumu beyazlatır.

    Doğal görüntülerin izotropik 1/f^α eğilimi silinir; geriye yalnızca YÖNE
    ve KONUMA bağlı (anizotropik) yapı — yani ızgara tepeleri — kalır.
    Yumuşatma, tek piksellik ölçüm gürültüsünün "çok sayıda örneğin maksimumu"
    etkisiyle şişmesini engeller; gerçek tepe Hann ana lobu yüzünden zaten
    2-3 piksele yayılmıştır.
    """
    _merkez, profil, indeks = radyal_profil(guc, bant_sayisi)
    beyaz = guc - profil[indeks].astype(np.float32)
    if yumusatma_sigma > 0:
        beyaz = cv2.GaussianBlur(beyaz, (0, 0), yumusatma_sigma)
    return beyaz.astype(np.float32)


def z_olcegi(beyaz: np.ndarray, maske: np.ndarray) -> np.ndarray:
    """Beyazlatılmış spektrumu maske içindeki ortalama/std ile z'ye çevirir."""
    degerler = beyaz[maske]
    ort = float(np.mean(degerler)) if degerler.size else 0.0
    std = float(np.std(degerler)) if degerler.size else 0.0
    return ((beyaz - ort) / max(std, 1e-6)).astype(np.float32)


def frekans_indeksi(n: int, f: float) -> int:
    """Normalize frekansı (çevrim/piksel) fftshift'li dizi indeksine çevirir."""
    return int(np.clip(round(f * n) + n // 2, 0, n - 1))


def nokta_z(z: np.ndarray, fy: float, fx: float, yaricap: int) -> float:
    """
    Belirli bir frekans noktasındaki en yüksek z değeri.

    Küçük bir komşuluk taranır: pencereleme, kırpma fazı ve tam sayı olmayan
    ızgara hizası tepeyi 1-2 piksel kaydırabilir. `moire` kanalından farkı,
    burada tepenin YERİ ARANMAZ — kuram tarafından ÖNCEDEN SÖYLENEN noktaya
    bakılır. Bu, "tesadüfen bulunan en büyük tepe" yanlılığını ortadan kaldırır.
    """
    n = z.shape[0]
    r = frekans_indeksi(n, fy)
    c = frekans_indeksi(n, fx)
    r0, r1 = max(0, r - yaricap), min(n, r + yaricap + 1)
    c0, c1 = max(0, c - yaricap), min(n, c + yaricap + 1)
    pencere = z[r0:r1, c0:c1]
    return float(np.max(pencere)) if pencere.size else 0.0


def sekizde_bir_izgara(cift_mi: bool) -> list[tuple[float, float]]:
    """
    k/8 ızgara noktaları — deepfake süzgecinin ayırt edici geometrisi.

    `cift_mi=True`  -> (a/8, b/8) noktalarında a ve b'nin İKİSİ de çift:
        yani {0, ±1/4, ±1/2} çarpım kafesi. Bir üretici ağın ardışık 2 kat
        büyütme (transposed conv / pixel shuffle) katmanları spektral
        kopyaları TAM OLARAK buraya koyar.
    `cift_mi=False` -> a ya da b tek: {±1/8, ±3/8} içeren noktalar. Bu
        frekansları 2 kat büyütme ÜRETEMEZ; bunlar 8x8 JPEG blok ızgarasının
        imzasıdır.

    İki kümeyi ayrı ölçmek şu karıştırmayı önler: JPEG blok ızgarası da 1/4 ve
    1/2'de tepe yapar (çünkü 2/8 ve 4/8 aynı zamanda k/8 kafesindedir). Yalnızca
    çift kümeye bakan bir ölçüm, sıradan bir JPEG'i üretici model sanardı.
    """
    noktalar: list[tuple[float, float]] = []
    for a in range(-4, 5):
        for b in range(-4, 5):
            if a == 0 and b == 0:
                continue
            her_ikisi_cift = (a % 2 == 0) and (b % 2 == 0)
            if her_ikisi_cift != cift_mi:
                continue
            fy, fx = a / 8.0, b / 8.0
            # Hermityen eş (-fy,-fx) aynı değeri taşır; her çiftten birini al.
            if (fy, fx) < (0.0, 0.0) or (fy == 0.0 and fx < 0.0):
                continue
            noktalar.append((fy, fx))
    return noktalar


def ust_ortalama(degerler: list[float], k: int) -> float:
    """En büyük k değerin ortalaması (liste kısa ise tamamının)."""
    if not degerler:
        return 0.0
    sirali = sorted(degerler, reverse=True)[: max(1, k)]
    return float(np.mean(sirali))


def dogru_uydur(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """
    En küçük kareler doğru uydurma.

    Dönüş: (egim, kesisim, artik_rms). Nokta sayısı 3'ten azsa (0, 0, nan).
    """
    if x.size < 3:
        return 0.0, 0.0, float("nan")
    A = np.vstack([x, np.ones_like(x)]).T
    cozum, *_ = np.linalg.lstsq(A, y, rcond=None)
    egim, kesisim = float(cozum[0]), float(cozum[1])
    artik = y - (egim * x + kesisim)
    return egim, kesisim, float(np.sqrt(np.mean(artik**2)))


def yuksek_gecirgen(g: np.ndarray, sigma: float) -> np.ndarray:
    """R_σ = I − G_σ * I  (kalıntı/artık görüntü)."""
    yumusak = cv2.GaussianBlur(
        g, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT
    )
    return g - yumusak


def basiklik(x: np.ndarray) -> float:
    """E[(x−μ)⁴]/σ⁴ — normal dağılımda 3. Sabit dizide NaN."""
    d = np.asarray(x, dtype=np.float64).ravel()
    std = float(d.std())
    if std < 1e-9:
        return float("nan")
    z = (d - float(d.mean())) / std
    return float(np.mean(z**4))


def degisim_katsayisi(x: np.ndarray) -> float:
    """std/|ortalama| — ölçekten bağımsız oynaklık. Ortalama ~0 ise NaN."""
    d = np.asarray(x, dtype=np.float64).ravel()
    if d.size < 2:
        return float("nan")
    ort = float(np.mean(d))
    if abs(ort) < 1e-12:
        return float("nan")
    return float(np.std(d) / abs(ort))
