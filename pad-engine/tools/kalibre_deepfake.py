"""
Deepfake süzgeci eşik kalibrasyonu.

Bu araç, `pad/channels/` altındaki deepfake kanallarının SAF ÖLÇÜM
fonksiyonlarını (genai_olcumleri, cfa_olcumleri, harman_olcumleri,
zamansal_genai_olcumleri) bilinen pozitif/negatif örneklere uygulayıp her
göstergenin ERİŞİLEBİLİR ARALIĞINI basar. Kanal dosyalarındaki eşik sabitleri
bu çıktıdan okunarak konur — tahminle değil.

Kullanım
--------
    py -3 tools/kalibre_deepfake.py                 # sentetik + data/eval
    py -3 tools/kalibre_deepfake.py --dizin YOL     # kendi görüntülerinizle

`--dizin` verildiğinde oradaki her görüntü "negatif" (gerçek) sayılır ve
aynı zamanda üzerlerine sentetik manipülasyonlar uygulanıp pozitif üretilir.
Gerçek deepfake veri kümesi elinize geçtiğinde doğru kullanım budur:
gerçekleri `--dizin` ile, sahteleri `--sahte-dizin` ile verin.

DÜRÜSTLÜK NOTU
--------------
Sentetik pozitifler gerçek bir üretici ağın çıktısı DEĞİLDİR; üretici ağların
bıraktığı FİZİKSEL İZLERİ (2x büyütme kafesi, bant sınırı, CFA yokluğu,
harmanlama basamağı, kare kare yeniden üretim) modelleyen vekillerdir. Buradan
çıkan eşikler algoritmanın AYIRT ETME YETENEĞİNİ gösterir; sahadaki doğruluğu
göstermez. Gerçek veri geldiğinde bu araç yeniden çalıştırılmalıdır.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pad.channels.blend import harman_olcumleri
from pad.channels.cfa import cfa_olcumleri
from pad.channels.genai_spectrum import genai_olcumleri
from pad.channels.temporal_genai import zamansal_genai_olcumleri
from pad.dsp import karesel_kirp
from pad.io_utils import gri, yuz_bul
from pad.types import AnalysisContext, Frame

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = W = 512
VARSAYILAN_BBOX = (W // 2 - 130, H // 2 - 160, 260, 320)


# ---------------------------------------------------------------------------
# taban görüntü üreticileri
# ---------------------------------------------------------------------------
def dokulu_taban(
    seed: int = 1, h: int = H, w: int = W, yuz_kenar: int | None = None
) -> np.ndarray:
    """
    Sentetik 'gerçek fotoğraf' tabanı — üç tasarım kısıtıyla.

    (1) YÜZ HAAR İLE BULUNABİLİR OLMALI. `pad.io_utils.yuz_bul` bir Haar
        kaskadıdır ve göz/kaş/burun/ağız kontrast örüntüsü olmadan yüz
        bulamaz. Yüz bulunamazsa `harman_siniri`, `zamansal_genai` ve
        `sensor_izi` kanalları hiç çalışmaz — süzgecin yarısı ölçülemez.
        (Bunu ilk sürümde ölçtük: üç kanal da confidence=0 dönüyordu.)

    (2) YÜZ OVALİNDE DİKİŞ OLMAMALI. Ten tonu ve mikro doku, SERT bir maskeyle
        değil yumuşak geçişle uygulanır; mikro doku ayrıca TÜM kareye
        serpilir. Aksi hâlde negatif örneklerin kendisi birer kompozit olur ve
        `harman_siniri` haklı olarak ateşler (mevcut `data/eval` setinin sorunu
        tam olarak budur — bkz. make_deepfake_dataset.py açıklaması).

    (3) SAHNEDE YAPI OLMALI. Saf Gauss gürültüsünden oluşan bir taban,
        kalıntı basıklığını K_R ≈ 3'e (normal dağılıma) oturtur; gerçek
        fotoğraflarda kenarlar yüzünden K_R ≈ 6.3-6.9'dur ve `residual`
        kanalı bu bandı bekler. Yapısız bir taban, her negatifte residual'ı
        ateşletirdi (ölçtük: skor 0.51). Bu yüzden sahneye kenarlar konur.
    """
    # `yuz_kenar`: yüz geometrisinin ölçek referansı. Video tuvali kadrajdan
    # büyüktür (tam sayı kaydırma payı); yüz o payla birlikte büyümemeli,
    # yoksa kadrajı doldurur ve arka plan bölgesi ölçülemez hâle gelir.
    k = int(yuz_kenar) if yuz_kenar else min(h, w)
    # Yüz, kadrajın yaklaşık yarısını kaplar. Daha büyüğü gerçekçi olmazdı ve
    # daha önemlisi ARKA PLAN BIRAKMAZDI: `harman_siniri` (r>1.5 bölgesi) ve
    # `zamansal_genai` (yüz dışı bölge) karşılaştırma için arka plana muhtaçtır.
    fk = k * 0.66
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    isik = (0.72 + 0.55 * (1.0 - xx / w)).astype(np.float32)

    # --- arka plan: koyu, yapılı sahne ---
    img = np.full((h, w, 3), (58.0, 54.0, 50.0), np.float32) * isik[..., None]
    # (3) sahne kenarları: kalıntı dağılımına ağır kuyruk kazandırır
    for _ in range(7):
        x0 = int(r.integers(0, w))
        y0 = int(r.integers(0, h))
        x1 = int(np.clip(x0 + r.integers(-w // 3, w // 3), 0, w))
        y1 = int(np.clip(y0 + r.integers(-h // 3, h // 3), 0, h))
        ton = float(r.uniform(28, 132))
        cv2.rectangle(img, (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1)),
                      (ton, ton * 0.94, ton * 0.88), -1)
    for _ in range(5):
        p0 = (int(r.integers(0, w)), int(r.integers(0, h)))
        p1 = (int(r.integers(0, w)), int(r.integers(0, h)))
        ton = float(r.uniform(20, 150))
        cv2.line(img, p0, p1, (ton, ton, ton * 1.05), int(r.integers(1, 4)))

    # --- (2) yüz: ten tonu YUMUŞAK maskeyle ---
    cx, cy = w // 2, h // 2
    ax, ay = int(fk *0.30), int(fk *0.38)
    maske = np.zeros((h, w), np.float32)
    cv2.ellipse(maske, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
    maske = cv2.GaussianBlur(maske, (0, 0), max(6.0, min(h, w) * 0.030))[..., None]
    ten = np.array([152.0, 172.0, 202.0], np.float32) * isik[..., None]
    img = img * (1.0 - maske) + ten * maske

    # --- mikro doku: TÜM kareye (yüz sınırında süreksizlik olmasın) ---
    for olcek, g in ((1, 6.0), (2, 9.0), (4, 13.0), (8, 17.0), (16, 20.0)):
        kaba = r.normal(0, 1, (max(2, h // olcek), max(2, w // olcek))).astype(np.float32)
        img += g * cv2.resize(kaba, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]

    img = np.clip(img, 0, 255).astype(np.uint8)

    # --- (1) yüz öğeleri: Haar kaskadının aradığı kontrast örüntüsü ---
    # Hepsi ovalin İÇİNDE kalır; oval sınırında basamak üretmezler.
    gz = max(4, int(fk *0.040))
    gx = int(fk *0.115)
    gy = cy - int(fk *0.085)
    for yon in (-1, 1):
        cv2.circle(img, (cx + yon * gx, gy), gz, (50, 45, 42), -1)
        cv2.circle(img, (cx + yon * gx, gy), max(2, gz // 2), (232, 232, 236), -1)
        cv2.circle(img, (cx + yon * gx, gy), max(1, gz // 4), (36, 32, 30), -1)
        cv2.ellipse(img, (cx + yon * gx, cy - int(fk *0.145)),
                    (int(fk *0.062), max(2, int(fk *0.018))), 0, 180, 360, (58, 53, 53),
                    max(3, int(fk *0.011)))
    cv2.ellipse(img, (cx, cy + int(fk *0.02)), (int(fk *0.032), int(fk *0.072)),
                0, 0, 360, (126, 142, 168), -1)
    cv2.ellipse(img, (cx, cy + int(fk *0.155)), (int(fk *0.085), int(fk *0.030)),
                0, 0, 180, (92, 72, 82), max(3, int(fk *0.009)))
    cv2.circle(img, (cx + int(fk *0.012), cy - int(fk *0.012)), max(3, int(fk *0.010)),
               (245, 245, 248), -1)
    img = cv2.GaussianBlur(img, (0, 0), 0.4)  # yalnızca öğe kenarlarını yumuşat

    # --- sensör greni (en ince oktav) ---
    return np.clip(img.astype(np.float32) + r.normal(0, 5.0, (h, w, 3)), 0, 255).astype(np.uint8)


def kamera_benzeri(img: np.ndarray) -> np.ndarray:
    """
    Görüntüyü gerçek bir kamera zincirinden geçirir: Bayer örnekleme + demosaic.

    Her piksel yalnızca TEK renk bileşenini tutar (RGGB düzeni), eksik iki
    bileşen OpenCV'nin demosaic'i ile enterpole edilir. Sonuç, gerçek bir
    fotoğraftaki CFA izinin birebir aynısını taşır — `sensor_izi` kanalının
    pozitif kontrolüdür.
    """
    h, w = img.shape[:2]
    h, w = h - (h % 2), w - (w % 2)
    kirpik = img[:h, :w]
    mozaik = np.zeros((h, w), dtype=np.uint8)
    b, g, r = kirpik[:, :, 0], kirpik[:, :, 1], kirpik[:, :, 2]
    mozaik[0::2, 0::2] = r[0::2, 0::2]   # R
    mozaik[0::2, 1::2] = g[0::2, 1::2]   # G
    mozaik[1::2, 0::2] = g[1::2, 0::2]   # G
    mozaik[1::2, 1::2] = b[1::2, 1::2]   # B
    demozaik = cv2.cvtColor(mozaik, cv2.COLOR_BayerBG2BGR).astype(np.float32)
    # ISP okuma gürültüsü: gerçek bir kamerada gürültünün bir kısmı demosaic'ten
    # SONRA da eklenir/kalır. Bu olmadan en ince oktav tamamen boşalır ve
    # `residual` kanalının ölçek bozunumu ölçümü doğal bandın dışına düşer
    # (ölçtük: 0.07, doğal fotoğrafta 0.41-0.44). CFA izini bastırmayacak kadar
    # küçük tutulur (ölçülen CFA gücü 0.99'dan ~0.6'ya iner, kapı 0.50'nin üstü).
    gurultu = np.random.default_rng(int(demozaik.sum()) % (2**31)).normal(0, 1.6, demozaik.shape)
    return np.clip(demozaik + gurultu, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# manipülasyon (pozitif) üreticileri
# ---------------------------------------------------------------------------
def buyutme(img: np.ndarray, kat: int, yontem: int) -> np.ndarray:
    """Görüntüyü küçültüp `kat` kez 2x büyüterek dyadik kafes izi bırakır."""
    h, w = img.shape[:2]
    kucuk = cv2.resize(img, (w // kat, h // kat), interpolation=cv2.INTER_AREA)
    guncel = kucuk
    for _ in range(int(np.log2(kat))):
        gh, gw = guncel.shape[:2]
        guncel = cv2.resize(guncel, (gw * 2, gh * 2), interpolation=yontem)
    return guncel


def transposed_conv_benzeri(img: np.ndarray) -> np.ndarray:
    """
    Transposed convolution'ın dama tahtası artefaktını taklit eder.

    2x büyütmede piksellerin yarısı sıfırla doldurulur (zero-insertion) ve
    ardından öğrenilmiş bir çekirdek uygulanır. Çekirdek ideal alçak geçiren
    OLMADIĞI için spektral kopyalar tam silinmez — Odena vd. 2016'nın
    anlattığı durum budur.
    """
    h, w = img.shape[:2]
    kucuk = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
    seyrek = np.zeros((h, w, 3), dtype=np.float32)
    seyrek[0::2, 0::2] = kucuk * 4.0  # zero-insertion (enerji korunumu için x4)
    cekirdek = np.array([[0.06, 0.24, 0.34, 0.24, 0.06]], dtype=np.float32)
    cekirdek = cekirdek.T @ cekirdek
    cekirdek /= cekirdek.sum()
    return np.clip(cv2.filter2D(seyrek, -1, cekirdek), 0, 255).astype(np.uint8)


def difuzyon_benzeri(img: np.ndarray) -> np.ndarray:
    """
    Difüzyon çözücüsünün bant sınırlı çıktısını taklit eder.

    Güçlü gürültü giderme (en ince oktav silinir) + hafif keskinleştirme
    (bant kenarında yapay bir sırt bırakır). Sonuç: güç yasası yüksek
    frekansta kırılır, sensör gürültüsü tabanı yok olur.
    """
    yumusak = cv2.bilateralFilter(img, 9, 45, 9)
    keskin = cv2.addWeighted(yumusak, 1.55, cv2.GaussianBlur(yumusak, (0, 0), 2.0), -0.55, 0)
    return np.clip(keskin, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    ok, tampon = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(tampon, cv2.IMREAD_COLOR) if ok else img


def yuz_degistir(
    hedef: np.ndarray, kaynak: np.ndarray, bbox: tuple[int, int, int, int], tuy: int = 21
) -> np.ndarray:
    """
    Klasik face-swap: kaynak yüzü oval, tüylenmiş bir maskeyle hedefe harmanlar.

    Kaynak yüz bilinçli olarak FARKLI bir üretim zincirinden geçirilir
    (2x büyütme + gürültü giderme), böylece iki bölgenin gürültü parmak izi
    ayrışır — `harman_siniri` kanalının aradığı durum tam olarak budur.
    """
    h, w = hedef.shape[:2]
    x, y, bw, bh = bbox
    uretilen = difuzyon_benzeri(buyutme(kaynak, 2, cv2.INTER_LINEAR))
    if uretilen.shape[:2] != (h, w):
        uretilen = cv2.resize(uretilen, (w, h), interpolation=cv2.INTER_LINEAR)
    maske = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(maske, (x + bw // 2, y + bh // 2), (bw // 2, bh // 2), 0, 0, 360, 1.0, -1)
    maske = cv2.GaussianBlur(maske, (0, 0), tuy)[..., None]
    return np.clip(hedef * (1.0 - maske) + uretilen * maske, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# video üreticileri
# ---------------------------------------------------------------------------
def _kare_listesi(kareler: list[np.ndarray], bbox=None, fps: float = 25.0) -> AnalysisContext:
    """
    Kare listesinden bağlam kurar.

    `bbox=None` ise yüz kutusu İLK KAREDE `yuz_bul` ile aranır — gerçek boru
    hattı (`io_utils.video_yukle`) da tam olarak bunu yapar. Böylece kalibrasyon
    ölçümleri, değerlendirmede oluşacak koşulla birebir aynı olur.
    """
    if bbox is None:
        bbox = _bbox_bul(kareler[0])
    return AnalysisContext(
        frames=[Frame(bgr=k, index=i, ts=i / fps, face_bbox=bbox) for i, k in enumerate(kareler)],
        fps=fps,
        kaynak="sentetik.mp4",
        meta={"tur": "video"},
    )


PAY = 192  # video tuvalinin kadrajdan fazlası (tam sayı kaydırma için)


def gercek_video(n: int = 30, seed: int = 5, hareket: float = 1.0) -> AnalysisContext:
    """
    Gerçek video: sahne DÜZGÜN biçimde kayar, aydınlatma yavaşça dalgalanır,
    gürültü her karede bağımsız ama AYNI dağılımdan gelir.

    KRİTİK: kaydırma `warpAffine` ile DEĞİL, büyük bir tuvalden TAM SAYI
    kırpma ile yapılır. Alt-piksel warp bilineer ara değerleme uygular ve
    uyguladığı yumuşatma kaydırmanın ondalık kısmına göre kareden kareye
    değişir; bu, kalıntı enerjisine tamamen yapay bir titreme sokar (ölçtük:
    ρ₁ 0.20'ye düşüyor, yani gerçek video sahteden daha "beyaz" görünüyordu).
    Gerçek bir kamera sahneyi yeniden örneklemez — sensör ızgarası sabittir.
    """
    r = np.random.default_rng(seed)
    # yuz_kenar=W: yüz tuvalle DEĞİL kadrajla ölçeklenir, yoksa kadrajı doldurur
    # ve `zamansal_genai`in ihtiyaç duyduğu arka plan bölgesi kalmaz.
    taban = kamera_benzeri(dokulu_taban(seed, h=H + PAY, w=W + PAY, yuz_kenar=W))
    kareler = []
    for i in range(n):
        # Kadraj tuvalin ORTASINDAN başlar: 0. karede yüz merkezdedir (yüz
        # kutusu orada bulunur) ve iki yöne de kayacak pay kalır.
        ox = int(np.clip(PAY // 2 + round(hareket * i), 0, PAY))
        oy = int(np.clip(PAY // 2 + round(0.5 * hareket * i), 0, PAY))
        kare = taban[oy : oy + H, ox : ox + W].astype(np.float32)
        # yavaş aydınlatma dalgalanması: SÜREKLİ bir süreç (ρ₁ yüksek kalmalı)
        kare *= 1.0 + 0.03 * np.sin(2 * np.pi * i / 22.0)
        kare = np.clip(kare + r.normal(0, 3.0, kare.shape), 0, 255).astype(np.uint8)
        kareler.append(kare)
    return _kare_listesi(kareler)


def deepfake_video(
    n: int = 30, seed: int = 5, hareket: float = 1.0, genlik: float = 1.0
) -> AnalysisContext:
    """
    Kare kare yeniden üretilen yüz.

    Arka plan gerçek videodakiyle AYNI kalır; yalnızca yüz bölgesi her karede
    BAĞIMSIZ olarak yeniden sentezlenir. Kritik nokta üretim gücünün kareden
    kareye bağımsız örneklenmesidir — gerçek bir üreticinin davranışı budur ve
    zaman serisini "beyaz" yapan şey de budur. `genlik` bu bağımsız
    dalgalanmanın şiddetini ölçekler (0.45: zar zor görünen bir deepfake).
    """
    r = np.random.default_rng(seed + 1000)
    temel = gercek_video(n, seed, hareket=hareket)
    # Maske, kadrajda GERÇEKTEN bulunan yüzün üstüne oturmalı; sabit bir kutu
    # kullanmak yamayı yüzün yanına düşürür ve ölçüm anlamını yitirir.
    x, y, bw, bh = temel.primary.face_bbox or VARSAYILAN_BBOX
    maske = np.zeros((H, W), dtype=np.float32)
    cv2.ellipse(maske, (x + bw // 2, y + bh // 2), (bw // 2, bh // 2), 0, 0, 360, 1.0, -1)
    maske = cv2.GaussianBlur(maske, (0, 0), 15)[..., None]
    kareler = []
    for kare in temel.frames:
        img = kare.bgr.astype(np.float32)
        # her karede FARKLI ve BAĞIMSIZ bir üretim örneği
        guc = float(r.uniform(5.0, 5.0 + 9.0 * genlik))
        uretilen = cv2.bilateralFilter(kare.bgr, 9, guc * 6.0, 9).astype(np.float32)
        uretilen += r.normal(0, 1.0 + 2.5 * genlik, uretilen.shape).astype(np.float32)
        kareler.append(np.clip(img * (1 - maske) + uretilen * maske, 0, 255).astype(np.uint8))
    return _kare_listesi(kareler)


# ---------------------------------------------------------------------------
# ölçüm koşumu
# ---------------------------------------------------------------------------
def _bbox_bul(img: np.ndarray) -> tuple[int, int, int, int]:
    bulunan = yuz_bul(img)
    if bulunan is not None:
        return bulunan
    h, w = img.shape[:2]
    return (int(w * 0.25), int(h * 0.20), int(w * 0.50), int(h * 0.62))


def tek_kare_olc(ad: str, img: np.ndarray) -> dict[str, float]:
    """Bir görüntüden tüm tek-kare göstergelerini toplar."""
    bbox = _bbox_bul(img)
    pencere, _x0, _y0, n = karesel_kirp(img, bbox, 0.15)
    satir: dict[str, float] = {"_ad": ad}  # type: ignore[dict-item]
    if n > 0:
        satir.update(genai_olcumleri(gri(pencere)))
    satir.update(cfa_olcumleri(img))
    satir.update(harman_olcumleri(img, bbox))

    # CFA'nın asıl skorlanan göstergesi: yüz ile arka plan arasındaki iz farkı.
    h, w = img.shape[:2]
    x, y, bw, bh = bbox
    maske = np.zeros((h, w), dtype=bool)
    maske[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)] = True
    ic = cfa_olcumleri(img, maske)
    dis = cfa_olcumleri(img, ~maske)
    satir["cfa_yuz_gucu"] = ic["cfa_gucu"]
    satir["cfa_arkaplan_gucu"] = dis["cfa_gucu"]
    toplam = ic["cfa_gucu"] + dis["cfa_gucu"]
    satir["cfa_yuz_arkaplan_farki"] = (
        float(abs(dis["cfa_gucu"] - ic["cfa_gucu"]) / toplam)
        if np.isfinite(toplam) and toplam > 1e-9
        else float("nan")
    )
    return satir


ALANLAR_TEK = [
    ("dyadik_fazlasi", "dyadik fazlası  [SKORLANIR]"),
    ("dyadik_z", "  dyadik z"),
    ("jpeg_tarak_z", "  jpeg tarak z"),
    ("hf_sapma", "hf sapma        [SKORLANIR]"),
    ("spektral_alfa", "  spektral alfa"),
    ("uyum_artik_rms", "  uyum artık rms (skordan çıkarıldı)"),
    ("cfa_yuz_arkaplan_farki", "cfa yüz/arkaplan farkı  [SKORLANIR]"),
    ("cfa_arkaplan_gucu", "  cfa arka plan gücü (kapı)"),
    ("cfa_yuz_gucu", "  cfa yüz gücü"),
    ("cfa_gucu", "  cfa küresel güç"),
    ("halka_z", "halka karakter z  [SKORLANIR]"),
    ("halka_enerji_z", "  halka enerji z (skordan çıkarıldı)"),
    ("bozunum_uyumsuzlugu", "bozunum uyumsuz.  [SKORLANIR]"),
    ("enerji_uyumsuzlugu", "  enerji uyumsuz. (skordan çıkarıldı)"),
]

ALANLAR_VIDEO = [
    ("oran_beyazligi", "oran beyazlığı 1-ρ₁  [SKORLANIR]"),
    ("oran_ozilinti", "  ρ₁ özilinti"),
    ("oran_oynakligi", "oran oynaklığı CV  [SKORLANIR]"),
    ("basiklik_kararsizligi", "basıklık kararsız.  [SKORLANIR]"),
    ("yuz_cv", "  yüz CV"),
    ("arkaplan_cv", "  arka plan CV"),
    ("hareket_ort", "  hareket ort."),
]


def tablo_yaz(baslik: str, satirlar: list[dict], alanlar: list[tuple[str, str]]) -> None:
    print()
    print("=" * 108)
    print(f"  {baslik}")
    print("=" * 108)
    ad_genislik = max(len(str(s["_ad"])) for s in satirlar) + 2
    for anahtar, etiket in alanlar:
        print(f"\n  {etiket}")
        degerler = []
        for s in satirlar:
            v = s.get(anahtar, float("nan"))
            degerler.append((str(s["_ad"]), float(v) if v is not None else float("nan")))
        for ad, v in degerler:
            im = "   nan" if not np.isfinite(v) else f"{v:8.4f}"
            print(f"      {ad:<{ad_genislik}s} {im}")
        sonlu = [v for _a, v in degerler if np.isfinite(v)]
        if sonlu:
            print(f"      {'-> aralık':<{ad_genislik}s} "
                  f"[{min(sonlu):8.4f} .. {max(sonlu):8.4f}]")


def ornekleri_uret(taban: np.ndarray, ad_oneki: str = "") -> list[tuple[str, np.ndarray]]:
    """Bir taban görüntüden negatif/pozitif/karıştırıcı örnek kümesi üretir."""
    kamera = kamera_benzeri(taban)
    kaynak = dokulu_taban(seed=77)
    bbox = _bbox_bul(taban)
    p = ad_oneki
    return [
        # --- NEGATİF: gerçek kamera çıktısı ve masum işlemler ---------------
        (f"{p}N kamera (CFA)", kamera),
        (f"{p}N kamera+jpeg q92", jpeg(kamera, 92)),
        (f"{p}N kamera+jpeg q75", jpeg(kamera, 75)),
        (f"{p}N kamera+jpeg q40", jpeg(kamera, 40)),
        (f"{p}N kamera+çift jpeg", jpeg(jpeg(kamera, 90), 55)),
        (f"{p}N ham doku (CFA yok)", taban),
        # --- POZİTİF: üretici model izleri ----------------------------------
        (f"{p}P 2x nearest", buyutme(kamera, 2, cv2.INTER_NEAREST)),
        (f"{p}P 2x bilinear", buyutme(kamera, 2, cv2.INTER_LINEAR)),
        (f"{p}P 4x bilinear", buyutme(kamera, 4, cv2.INTER_LINEAR)),
        (f"{p}P transposed conv", transposed_conv_benzeri(kamera)),
        (f"{p}P difüzyon benzeri", difuzyon_benzeri(kamera)),
        (f"{p}P 2x+jpeg q80", jpeg(buyutme(kamera, 2, cv2.INTER_LINEAR), 80)),
        (f"{p}P yüz değiştirme", yuz_degistir(kamera, kaynak, bbox)),
        (f"{p}P yüz değiş.+jpeg85", jpeg(yuz_degistir(kamera, kaynak, bbox), 85)),
    ]


def temiz_taban_olc(adet: int = 12, dizin: str | None = None) -> int:
    """
    Kanal başına TEMİZ TABAN ölçer ve `pad/deepfake.py` için hazır tablo basar.

    Neden gerekli: kanalların bir kısmı manipüle edilmemiş bir kamera
    karesinde de yüksek ve neredeyse sabit bir skor üretir. Bu, o kanalın
    ayırt etme gücü değil, kalibrasyon kaymasıdır — ilgili eşikler demosaic
    zincirinden geçmemiş sentetik bir sete göre konmuştur. Mutlak skorları
    toplamak, temiz her kareyi şüpheli yapar. Süzgeç bu yüzden kanalın
    KENDİ tabanını aşan payını kullanır; bu araç o tabanı ölçer.
    """
    from pad.deepfake import DeepfakeSuzgeci
    from pad.types import AnalysisContext, Frame

    suzgec = DeepfakeSuzgeci()
    toplu: dict[str, list[float]] = {}
    kaynaklar: list[tuple[str, np.ndarray]] = []

    if dizin:
        yollar = sorted(
            y for kalip in ("*.png", "*.jpg", "*.jpeg", "*.bmp")
            for y in glob.glob(os.path.join(dizin, kalip))
        )[:adet]
        for yol in yollar:
            img = cv2.imread(yol, cv2.IMREAD_COLOR)
            if img is not None:
                kaynaklar.append((os.path.basename(yol), img))
    else:
        rng = np.random.default_rng(4242)
        for i in range(adet):
            kamera = kamera_benzeri(dokulu_taban(1000 + 37 * i))
            kaynaklar.append((f"sentetik_{i:02d}", jpeg(kamera, int(rng.integers(84, 97)))))

    if not kaynaklar:
        print("HATA: ölçülecek temiz görüntü bulunamadı.")
        return 1

    print(f"{len(kaynaklar)} TEMİZ kare üzerinde kanal tabanları ölçülüyor...")
    for ad, img in kaynaklar:
        ctx = AnalysisContext(
            frames=[Frame(bgr=img, face_bbox=_bbox_bul(img))], fps=0.0, kaynak=ad
        )
        rapor = suzgec.calistir(ctx)
        for c in rapor.pad.channels:
            if c.error is None and c.confidence > 0.0:
                toplu.setdefault(c.name, []).append(float(c.attack_score))

    print()
    print("=" * 78)
    print("  TEMİZ TABAN ÖLÇÜMÜ — pad/deepfake.py içindeki TEMIZ_TABAN tablosu")
    print("=" * 78)
    print(f"  {'kanal':<18}{'medyan':>9}{'ort':>9}{'std':>8}{'maks':>8}{'n':>5}")
    tablo: dict[str, float] = {}
    for kanal in sorted(toplu):
        d = np.asarray(toplu[kanal], dtype=np.float64)
        # Taban olarak MEDYAN alınır: tek bir aykırı kare tabanı şişirip
        # kanalı sağır etmesin.
        tablo[kanal] = float(np.median(d))
        print(f"  {kanal:<18}{np.median(d):9.3f}{d.mean():9.3f}{d.std():8.3f}"
              f"{d.max():8.3f}{d.size:5d}")
    print()
    print("  Kopyalanacak tablo:")
    print("  TEMIZ_TABAN = {")
    for kanal, v in sorted(tablo.items(), key=lambda kv: -kv[1]):
        print(f'      "{kanal}": {v:.2f},')
    print("  }")
    print()
    print("  NOT: bu sayılar SENTETİK kamera karelerinden geldi. Gerçek")
    print("  cihazınızdan çekilmiş temiz kareler için --taban --dizin YOL kullanın;")
    print("  saha kalibrasyonu için doğru yol budur.")
    return 0


def _esik_oner(gercek_riskler: list[float], sahte_riskler: list[float], veri_kaynagi: str, mevcut_suphe: float, mevcut_yuksek: float) -> tuple[float, float]:
    if not gercek_riskler or not sahte_riskler:
        return mevcut_suphe, mevcut_yuksek
    g = np.asarray(gercek_riskler, dtype=np.float64)
    s = np.asarray(sahte_riskler, dtype=np.float64)
    # EER'e yakın dengeli karar eşiği (ızgara arama, deterministik)
    adaylar = np.linspace(1.0, 99.0, 197)
    en_iyi_esik = float(np.median(np.concatenate([g, s])))
    en_iyi_hata = 2.0
    for t in adaylar:
        bpcer = float(np.mean(g >= t))
        apcer = float(np.mean(s < t))
        fark = abs(bpcer - apcer)
        acer = 0.5 * (bpcer + apcer)
        skor = acer + 0.05 * fark
        if skor < en_iyi_hata:
            en_iyi_hata = skor
            en_iyi_esik = float(t)
    suphe = float(np.clip(en_iyi_esik, 5.0, 85.0))
    if veri_kaynagi == "sentetik":
        # Sentetik kalibrasyonda otomatik RET eşiği muhafazakâr tutulur.
        yuksek = float(np.clip(max(suphe + 15.0, float(np.max(s)) + 5.0, mevcut_yuksek), suphe + 5.0, 95.0))
    else:
        p95_gercek = float(np.percentile(g, 95))
        p75_sahte = float(np.percentile(s, 75))
        yuksek = float(np.clip(max(suphe + 10.0, p95_gercek + 5.0, p75_sahte), suphe + 5.0, 95.0))
    return round(suphe, 2), round(yuksek, 2)


def profil_kalibre_et(kume, mod: str = "deepfake", max_kare: int = 30):
    """Veri kümesinden sürümlü CalibrationProfile üretir (deterministik)."""
    from pad.calibration import CalibrationProfile
    from pad.deepfake import DeepfakeSuzgeci, taban_duzeltilmis
    from pad.engine import PadEngine
    from pad.fusion import fuzyon
    from pad.io_utils import baglam_olustur

    gercek_ornekler = [o for o in kume.ornekler if o.etiket == 0]
    sahte_ornekler = [o for o in kume.ornekler if o.etiket == 1]
    profil = CalibrationProfile.default()
    profil.profile_name = f"{kume.veri_seti or kume.format}_{kume.veri_kaynagi}"
    profil.data_source = kume.veri_kaynagi
    profil.dataset_name = kume.veri_seti or kume.format
    profil.sample_counts = {"gercek": len(gercek_ornekler), "sahte": len(sahte_ornekler)}
    if kume.veri_kaynagi == "sentetik":
        profil.notes = (
            "Sentetik veri kümesinden kalibre edildi. Saha doğruluğu değildir; "
            "gerçek veri kümesi ile yeniden kalibrasyon gerekir."
        )
    else:
        profil.notes = (
            f"Yerel gerçek veri kümesinden ({profil.dataset_name}, format={kume.format}) "
            "deterministik olarak kalibre edildi."
        )

    # Bağlamları bir kez yükle (hem deepfake hem pad istenirse tekrar okuma yok)
    if mod in ("deepfake", "tumu"):
        suzgec = DeepfakeSuzgeci()
        ham_gercek: list[list] = []
        ham_sahte: list[list] = []
        kanal_taban_deger: dict[str, list[float]] = {}
        for o in kume.ornekler:
            ctx = baglam_olustur(o.yol, max_kare=max_kare)
            sonuclar = [k.analyze(ctx) for k in suzgec.kanallar]
            if o.etiket == 0:
                ham_gercek.append(sonuclar)
                for c in sonuclar:
                    if c.error is None and c.confidence > 0.0:
                        kanal_taban_deger.setdefault(c.name, []).append(float(c.attack_score))
            else:
                ham_sahte.append(sonuclar)

        for kad, degerler in kanal_taban_deger.items():
            profil.deepfake.clean_baseline[kad] = float(
                np.clip(np.median(np.asarray(degerler, dtype=np.float64)), 0.0, 0.95)
            )

        g_risk: list[float] = []
        s_risk: list[float] = []
        for sonuclar in ham_gercek:
            katki = taban_duzeltilmis(
                sonuclar,
                taban_tablosu=profil.deepfake.clean_baseline,
                varsayilan_taban=profil.deepfake.default_baseline,
            )
            r, _, _ = fuzyon(katki, profil.deepfake.weights)
            g_risk.append(r)
        for sonuclar in ham_sahte:
            katki = taban_duzeltilmis(
                sonuclar,
                taban_tablosu=profil.deepfake.clean_baseline,
                varsayilan_taban=profil.deepfake.default_baseline,
            )
            r, _, _ = fuzyon(katki, profil.deepfake.weights)
            s_risk.append(r)

        suphe, yuksek = _esik_oner(
            g_risk,
            s_risk,
            kume.veri_kaynagi,
            profil.deepfake.threshold_suspicious,
            profil.deepfake.threshold_high_risk,
        )
        profil.deepfake.threshold_suspicious = suphe
        profil.deepfake.threshold_high_risk = yuksek

    if mod in ("pad", "tumu"):
        motor = PadEngine()
        g_pad: list[float] = []
        s_pad: list[float] = []
        for o in kume.ornekler:
            rapor = motor.analiz_et_dosya(o.yol, max_kare=max_kare)
            if o.etiket == 0:
                g_pad.append(rapor.risk_score)
            else:
                s_pad.append(rapor.risk_score)
        suphe_p, yuksek_p = _esik_oner(
            g_pad,
            s_pad,
            kume.veri_kaynagi,
            profil.pad.threshold_suspicious,
            profil.pad.threshold_high_risk,
        )
        profil.pad.threshold_suspicious = suphe_p
        profil.pad.threshold_high_risk = yuksek_p

    profil.validate()
    return profil


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deepfake süzgeci eşik kalibrasyonu")
    ap.add_argument("--dizin", default=None, help="gerçek görüntü klasörü (negatif kabul edilir)")
    ap.add_argument("--sahte-dizin", default=None, help="bilinen sahte görüntü klasörü")
    ap.add_argument("--en-fazla", type=int, default=6, help="klasör başına örnek sayısı")
    ap.add_argument("--taban", action="store_true",
                    help="kanal başına TEMİZ TABAN ölç (pad/deepfake.py TEMIZ_TABAN tablosu)")
    ap.add_argument("--set", dest="set_yolu", default=None,
                    help="standart veri seti dizini (FaceForensics++, Celeb-DF, GenImage, CASIA-FASD, CSV)")
    ap.add_argument("--csv", dest="csv_yolu", default=None, help="etiketli CSV manifest dosyası")
    ap.add_argument("--format", default="auto",
                    choices=["auto", "csv", "dizin", "faceforensics", "celebdf", "genimage", "casia_fasd"])
    ap.add_argument("--veri-kaynagi", default="otomatik",
                    choices=["otomatik", "sentetik", "gercek"],
                    help="veri kaynağını açıkça etiketle (dürüstlük için)")
    ap.add_argument("--veri-adi", default="", help="raporda/profilde görünecek veri seti adı")
    ap.add_argument("--mod", default="deepfake", choices=["deepfake", "pad", "tumu"],
                    help="kalibre edilecek iş yükü")
    ap.add_argument("--max-kare", type=int, default=30)
    ap.add_argument("--max-ornek", type=int, default=None)
    ap.add_argument("--cikti-profil", default=None,
                    help="sürümlü JSON kalibrasyon profili çıktı yolu (ör. thresholds.json)")
    a = ap.parse_args(argv)

    if a.cikti_profil:
        from pad.calibration import kalibrasyon_kaydet
        from tools.datasets import veri_kumesi_yukle

        kume = veri_kumesi_yukle(
            set_yolu=a.set_yolu,
            csv_yolu=a.csv_yolu,
            gercek_dizin=a.dizin,
            sahte_dizin=a.sahte_dizin,
            format=a.format,
            veri_kaynagi=a.veri_kaynagi,
            veri_seti=a.veri_adi,
            max_ornek=a.max_ornek,
        )
        profil = profil_kalibre_et(kume, mod=a.mod, max_kare=a.max_kare)
        cikti_yol = kalibrasyon_kaydet(profil, a.cikti_profil)
        print(f"VERİ KAYNAĞI: {profil.data_source.upper()} ({profil.dataset_name})")
        print(f"Örnekler: {profil.sample_counts['gercek']} gerçek + {profil.sample_counts['sahte']} sahte")
        print(
            f"Deepfake eşikleri: şüpheli={profil.deepfake.threshold_suspicious:.2f}, "
            f"yüksek={profil.deepfake.threshold_high_risk:.2f}"
        )
        print(
            f"PAD eşikleri: şüpheli={profil.pad.threshold_suspicious:.2f}, "
            f"yüksek={profil.pad.threshold_high_risk:.2f}"
        )
        print(f"Kalibrasyon profili yazıldı: {cikti_yol}")
        return 0

    if a.taban:
        return temiz_taban_olc(adet=max(4, a.en_fazla * 2), dizin=a.dizin)

    satirlar: list[dict] = []

    if a.dizin or a.sahte_dizin:
        for etiket, dizin in (("N", a.dizin), ("P", a.sahte_dizin)):
            if not dizin:
                continue
            yollar = sorted(
                y for kalip in ("*.png", "*.jpg", "*.jpeg", "*.bmp")
                for y in glob.glob(os.path.join(dizin, kalip))
            )[: a.en_fazla]
            for yol in yollar:
                img = cv2.imread(yol, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                satirlar.append(tek_kare_olc(f"{etiket} {os.path.basename(yol)}", img))
    else:
        taban = dokulu_taban(1)
        for ad, img in ornekleri_uret(taban):
            satirlar.append(tek_kare_olc(ad, img))
        # data/eval'den birkaç gerçek örnek (mevcut sentetik değerlendirme seti)
        for yol in sorted(glob.glob(os.path.join(KOK, "data", "eval", "gercek", "*.png")))[:3]:
            img = cv2.imread(yol, cv2.IMREAD_COLOR)
            if img is not None:
                satirlar.append(tek_kare_olc(f"E {os.path.basename(yol)}", img))
        for yol in sorted(glob.glob(os.path.join(KOK, "data", "eval", "saldiri", "*.png")))[:3]:
            img = cv2.imread(yol, cv2.IMREAD_COLOR)
            if img is not None:
                satirlar.append(tek_kare_olc(f"E {os.path.basename(yol)}", img))

    tablo_yaz("TEK KARE GÖSTERGELERİ  (N=negatif, P=pozitif, E=mevcut eval seti)",
              satirlar, ALANLAR_TEK)

    # --- video göstergeleri ------------------------------------------------
    if not (a.dizin or a.sahte_dizin):
        video_satirlar = [
            {"_ad": "N gerçek video", **zamansal_genai_olcumleri(gercek_video())},
            {"_ad": "N gerçek (s9)", **zamansal_genai_olcumleri(gercek_video(seed=9))},
            {"_ad": "N gerçek durağan", **zamansal_genai_olcumleri(gercek_video(hareket=0.0))},
            {"_ad": "N gerçek hızlı hareket",
             **zamansal_genai_olcumleri(gercek_video(hareket=3.0))},
            {"_ad": "P deepfake video", **zamansal_genai_olcumleri(deepfake_video())},
            {"_ad": "P deepfake (s9)", **zamansal_genai_olcumleri(deepfake_video(seed=9))},
            {"_ad": "P deepfake hafif",
             **zamansal_genai_olcumleri(deepfake_video(genlik=0.45))},
        ]
        tablo_yaz("VİDEO GÖSTERGELERİ", video_satirlar, ALANLAR_VIDEO)

    print()
    print("  Eşikler, yukarıdaki N ve P kümelerinin arasındaki boşluğa konur.")
    print("  Kanal dosyalarındaki 'ÖLÇÜLEN ARALIK' yorumları bu çıktıdan yazılır.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

