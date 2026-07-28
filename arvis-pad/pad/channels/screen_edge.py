"""
Ekran/kağıt çerçevesi ve düzlemsel sınır tespiti kanalı.

Fiziksel gerekçe
----------------
Bir sunum saldırısında (presentation attack) kamera, canlı bir yüzü değil bir
"taşıyıcıyı" (PAI — presentation attack instrument) görür: telefon/tablet ekranı,
monitör ya da basılı fotoğraf/poster. Bu taşıyıcılar İKİ boyutlu ve SINIRLI
nesnelerdir; dolayısıyla sahnede canlı bir yüzde fiziksel karşılığı olmayan
yapılar bırakırlar:

1. Yüzü çevreleyen UZUN ve DÜZ kenarlar. Cihaz çerçevesi (bezel), ekranın parlak
   yüzeyi ile koyu kasa arasındaki keskin geçiş ya da kağıdın kenarı, görüntüde
   yüksek kontrastlı doğrusal süreksizlikler üretir. İnsan yüzü ve doğal sahne
   içerikleri bu ölçekte (kısa kenarın >%35'i) düz doğru parçası içermez.
2. Bu kenarlar birbirine DİKtir. Ekran/kağıt dikdörtgendir; perspektif projeksiyon
   altında bile karşılıklı kenarlar paralel, komşu kenarlar 90°'ye yakın kalır
   (düzlemsel homografi, açıları kamera eksenine dik düzlemde korur).
3. Çerçevenin DIŞINDA düşük dokulu, düz bölgeler bulunur: saldırgan cihazı
   genelde düz bir duvar/masa önünde tutar; ayrıca ekran dışı alan pozlama
   farkından dolayı düşük kontrastlı kalır.

Yöntem ve literatür dayanağı
----------------------------
- Kenar çıkarımı: Canny (J. Canny, "A Computational Approach to Edge Detection",
  IEEE TPAMI, 1986). Eşikler sabit verilmez; görüntü medyanına göre
  (alt, üst) = ((1-σ)·medyan, (1+σ)·medyan) biçiminde otomatik seçilir — pozlama
  değişimlerine karşı dayanıklıdır (yaygın "auto-canny" pratiği).
- Doğru parçası çıkarımı: olasılıksal Hough dönüşümü, cv2.HoughLinesP
  (Matas, Galambos, Kittler, "Robust Detection of Lines Using the Progressive
  Probabilistic Hough Transform", CVIU 2000).
- Çerçeve adayı: kenar haritası üzerinde kapalı kontur + Douglas–Peucker
  köşe indirgemesi (approxPolyDP) ile dörtgen arama. Bu yaklaşım PAD
  literatüründe "device/paper boundary cue" olarak geçer; ör. Wen, Han, Jain,
  "Face Spoof Detection with Image Distortion Analysis" (IEEE TIFS, 2015)
  taşıyıcı sınırlarını ayırt edici ipucu olarak kullanır; MSU-MFSD / REPLAY-ATTACK
  veri kümelerinde ekran çerçevesi baskın işarettir.

Kanalın sınırları (dürüstlük notu)
----------------------------------
Kadraja giren kapı pervazı, pencere, tablo çerçevesi, raf gibi mimari yapılar
aynı ipucunu taklit edebilir. Bu yüzden çerçeve skoru tek başına karar vermez,
arka plan kenar yoğunluğu yüksekse güven düşürülür ve yanlış pozitif riski
kanıt metninde açıkça belirtilir.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, sigmoid_esik
from ..types import SALDIRI_EKRAN_REPLAY, AnalysisContext, ChannelResult

# --- ön işleme sabitleri ---------------------------------------------------
# Çalışma çözünürlüğü: cihaz çerçevesi kaba bir yapıdır, 720 px kısa kenar
# fazlasıyla yeterlidir; Hough + kontur maliyetini sabit tutar (hız hedefi).
ISLEM_MAX_KENAR = 720
# Sensör gürültüsü Canny'de sahte kısa kenarlar üretir; 5x5 Gauss ile bastırılır,
# çerçeve gibi yüksek kontrastlı gerçek kenarlar bu bulanıklıktan etkilenmez.
ON_BULANIK_CEKIRDEK = 5
ON_BULANIK_SIGMA = 1.2
# Canny otomatik eşik yayılımı (medyanın ±%33'ü) — auto-canny'nin klasik değeri.
CANNY_SIGMA = 0.33
CANNY_MIN_ARALIK = 30  # düşük kontrastlı karede eşiklerin çakışmasını önler

# --- Hough sabitleri -------------------------------------------------------
# Akümülatör eşiği ve minimum parça uzunluğu kısa kenara oranlanır: aynı sabitler
# 480p ve 4K'da aynı fiziksel yapıyı yakalar.
HOUGH_ESIK_ORAN = 0.10
HOUGH_MIN_UZUNLUK_ORAN = 0.20
HOUGH_MAX_BOSLUK_ORAN = 0.012  # aynı kenarın küçük kopmalarını köprüle
HOUGH_MAX_CIZGI = 400  # patolojik (gürültülü) girdilerde maliyeti sınırla

# --- çizgi birleştirme -----------------------------------------------------
# Kalın bir çerçeve kenarı Hough'tan onlarca kopya parça olarak döner; sayımların
# şişmemesi için (açı, normal uzaklık) uzayında kümelenir.
BIRLESTIRME_ACI_TOL = 6.0  # derece
BIRLESTIRME_MESAFE_ORAN = 0.02  # kısa kenarın %2'si

# --- ölçüm eşikleri --------------------------------------------------------
UZUN_CIZGI_ORAN = 0.35  # görev tanımı: "uzun" = kısa kenarın %35'inden uzun
DIK_ACI_TOLERANS = 10.0  # dik çift: 90° ± 10°
YON_TOLERANS = 12.0  # yatay/dikey sınıflandırma toleransı (perspektif payı)

# Çerçeve adayı: yüzü içermeli ve karenin %20-%95'ini kaplamalı. %20 altı yüzden
# küçük bir nesnedir (çerçeve olamaz), %95 üstü kadraj sınırının kendisidir.
CERCEVE_MIN_ALAN_ORAN = 0.20
CERCEVE_MAX_ALAN_ORAN = 0.95
CERCEVE_KENAR_UZUNLUK_ORAN = 0.30  # kenar, ilgili boyutun en az %30'unu kaplamalı
YUZ_ORTUSME_ORANI = 0.60  # kenar, yüz genişliğinin/yüksekliğinin %60'ını görmeli
EKSIK_KENAR_CARPANI = 0.70  # 4 kenarın hepsi görünmüyorsa kısmi kredi
KONTUR_DIK_ACI_TOLERANS = 30.0  # dörtgen köşesinin 90°'den sapma bütçesi
KONTUR_MAX_ADAY = 25  # en büyük N kontur incelenir

# Düz alan: 16x16 blok ızgarasında kenar yoğunluğu %2'nin altındaki bloklar
# "dokusuz" sayılır (düz duvar / pozlanmamış çerçeve dışı bölge).
IZGARA = 16
DUZ_BLOK_KENAR_ESIGI = 0.02

# --- skor sigmoid eşikleri -------------------------------------------------
# Dik çift: tek bir dikdörtgen köşesi (1 çift) doğal sahnede sık; 2+ çift
# (yani en az üç kenarın buluşması) çerçeve lehine güçlü kanıttır.
DIK_CIFT_ESIK = 1.5
DIK_CIFT_KESKINLIK = 1.2
# Uzun çizgi: 2-3 uzun düz kenar doğal sahnede görülebilir, 4+ tipik cihaz kasası.
UZUN_CIZGI_ESIK = 2.5
UZUN_CIZGI_KESKINLIK = 1.0
# Düz alan: karenin yarısından fazlası dokusuzsa taşıyıcı-önünde-duvar senaryosu.
DUZ_ALAN_ESIK = 0.55
DUZ_ALAN_KESKINLIK = 7.0
# Birleşik ham skoru karar ölçeğine oturtan son sigmoid.
BIRLESIK_ESIK = 0.45
BIRLESIK_KESKINLIK = 8.0

# --- füzyon ağırlıkları (toplam 1.0) --------------------------------------
AGIRLIK_CERCEVE = 0.50  # ana bileşen
AGIRLIK_DIK_CIFT = 0.20
AGIRLIK_UZUN_CIZGI = 0.15
AGIRLIK_DUZ_ALAN = 0.15

# --- güven sabitleri -------------------------------------------------------
GUVEN_TABAN = 0.85
GUVEN_YUZ_YOK = 0.50  # yüz yoksa çerçeve/yüz ilişkisi kurulamaz
KUCUK_GORUNTU_KENAR = 240  # bu kısa kenarın altında Hough istatistiği zayıflar
COK_KUCUK_GORUNTU_KENAR = 120
KUCUK_GORUNTU_CARPANI = 0.60
COK_KUCUK_GORUNTU_CARPANI = 0.40
KARMASIK_KENAR_YOGUNLUGU = 0.16  # bunun üstü: kalabalık arka plan, YP riski
KARMASIK_CARPANI = 0.70
BOS_KENAR_YOGUNLUGU = 0.002  # neredeyse hiç kenar yok: ölçülecek yapı yok
BOS_CARPANI = 0.70


def _aci_farki(a: float, b: float) -> float:
    """İki doğru yönelimi arasındaki fark (0..90, mod 180)."""
    d = abs(float(a) - float(b)) % 180.0
    return d if d <= 90.0 else 180.0 - d


def _canny_otomatik(g: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Medyan tabanlı otomatik eşikli Canny kenar haritası."""
    medyan = float(np.median(g))
    alt = int(max(0.0, (1.0 - CANNY_SIGMA) * medyan))
    ust = int(min(255.0, (1.0 + CANNY_SIGMA) * medyan))
    if ust - alt < CANNY_MIN_ARALIK:  # çok koyu/çok açık kare
        orta = int(np.clip(medyan, CANNY_MIN_ARALIK, 255 - CANNY_MIN_ARALIK))
        alt, ust = orta - CANNY_MIN_ARALIK // 2, orta + CANNY_MIN_ARALIK // 2
    return cv2.Canny(g, alt, ust, L2gradient=True), alt, ust


def _cizgileri_cikar(kenarlar: np.ndarray, kisa: int) -> list[dict[str, float]]:
    """HoughLinesP ile doğru parçalarını çıkarır; her parça sözlük olarak döner."""
    ham = cv2.HoughLinesP(
        kenarlar,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(25, int(HOUGH_ESIK_ORAN * kisa)),
        minLineLength=float(HOUGH_MIN_UZUNLUK_ORAN * kisa),
        maxLineGap=float(max(2.0, HOUGH_MAX_BOSLUK_ORAN * kisa)),
    )
    if ham is None:
        return []
    parcalar: list[dict[str, float]] = []
    for x1, y1, x2, y2 in ham.reshape(-1, 4)[:HOUGH_MAX_CIZGI]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        uzunluk = float(np.hypot(dx, dy))
        if uzunluk < 1.0:
            continue
        parcalar.append(
            {
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "uzunluk": uzunluk,
                "aci": float(np.degrees(np.arctan2(dy, dx)) % 180.0),
            }
        )
    return parcalar


def _cizgileri_birlestir(parcalar: list[dict[str, float]], mesafe_tol: float) -> list[dict[str, float]]:
    """
    Eş doğrultulu parçaları tek kenara indirger.

    Küme kimliği (yönelim, orijine normal uzaklık) çiftidir — Hough parametre
    uzayının kendisi. Aynı kümedeki uç noktalar kenar doğrultusuna izdüşürülüp
    en uzak iki nokta kenarın gerçek uzanımı olarak alınır.
    """
    kumeler: list[dict] = []
    for p in sorted(parcalar, key=lambda q: -q["uzunluk"]):
        n = np.radians(p["aci"] + 90.0)  # normal yönü
        r = p["x1"] * np.cos(n) + p["y1"] * np.sin(n)
        hedef = None
        for k in kumeler:
            if _aci_farki(p["aci"], k["aci"]) <= BIRLESTIRME_ACI_TOL and abs(r - k["r"]) <= mesafe_tol:
                hedef = k
                break
        if hedef is None:
            kumeler.append(
                {
                    "aci": p["aci"],
                    "r": float(r),
                    "noktalar": [(p["x1"], p["y1"]), (p["x2"], p["y2"])],
                }
            )
        else:
            hedef["noktalar"].append((p["x1"], p["y1"]))
            hedef["noktalar"].append((p["x2"], p["y2"]))

    birlesik: list[dict[str, float]] = []
    for k in kumeler:
        yon = np.array([np.cos(np.radians(k["aci"])), np.sin(np.radians(k["aci"]))], dtype=np.float64)
        noktalar = np.asarray(k["noktalar"], dtype=np.float64)
        t = noktalar @ yon
        p0 = noktalar[int(np.argmin(t))]
        p1 = noktalar[int(np.argmax(t))]
        birlesik.append(
            {
                "x1": float(p0[0]),
                "y1": float(p0[1]),
                "x2": float(p1[0]),
                "y2": float(p1[1]),
                "uzunluk": float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])),
                "aci": float(k["aci"]),
            }
        )
    return birlesik


def _alan_faktoru(oran: float) -> float:
    """Çerçeve alan payının kabul edilebilirliği (%20-%95 bandı dışında söner)."""
    if CERCEVE_MIN_ALAN_ORAN <= oran <= CERCEVE_MAX_ALAN_ORAN:
        return 1.0
    if oran < CERCEVE_MIN_ALAN_ORAN:
        return float(max(0.0, oran / CERCEVE_MIN_ALAN_ORAN))
    return float(max(0.0, (1.0 - oran) / (1.0 - CERCEVE_MAX_ALAN_ORAN)))


def _cerceve_skoru_cizgi(
    kenar_cizgileri: list[dict[str, float]],
    H: int,
    W: int,
    yuz_kutu: tuple[float, float, float, float],
) -> tuple[float, tuple[int, int, int, int] | None, float]:
    """
    Yüzü kutulayan dört kenarı (üst/alt/sol/sağ) doğrudan çizgilerden arar.

    Bir kenarın aday sayılması için: doğru yönelimde olmalı, yüzün ilgili
    tarafında kalmalı, yüz genişliğinin/yüksekliğinin çoğunu kapsamalı ve
    kadrajın anlamlı bir bölümü kadar uzun olmalı.
    """
    fx0, fy0, fx1, fy1 = yuz_kutu
    fw = max(1.0, fx1 - fx0)
    fh = max(1.0, fy1 - fy0)

    ust: list[dict[str, float]] = []
    alt: list[dict[str, float]] = []
    sol: list[dict[str, float]] = []
    sag: list[dict[str, float]] = []

    for k in kenar_cizgileri:
        aci = k["aci"]
        x_min, x_max = min(k["x1"], k["x2"]), max(k["x1"], k["x2"])
        y_min, y_max = min(k["y1"], k["y2"]), max(k["y1"], k["y2"])
        if min(aci, 180.0 - aci) <= YON_TOLERANS:  # yatay kenar
            if k["uzunluk"] < CERCEVE_KENAR_UZUNLUK_ORAN * W:
                continue
            ortusme = max(0.0, min(x_max, fx1) - max(x_min, fx0)) / fw
            if ortusme < YUZ_ORTUSME_ORANI:
                continue
            y_orta = 0.5 * (k["y1"] + k["y2"])
            if y_orta < fy0:
                ust.append(k)
            elif y_orta > fy1:
                alt.append(k)
        elif abs(aci - 90.0) <= YON_TOLERANS:  # dikey kenar
            if k["uzunluk"] < CERCEVE_KENAR_UZUNLUK_ORAN * H:
                continue
            ortusme = max(0.0, min(y_max, fy1) - max(y_min, fy0)) / fh
            if ortusme < YUZ_ORTUSME_ORANI:
                continue
            x_orta = 0.5 * (k["x1"] + k["x2"])
            if x_orta < fx0:
                sol.append(k)
            elif x_orta > fx1:
                sag.append(k)

    taraflar = (ust, alt, sol, sag)
    kenar_var = sum(1 for t in taraflar if t)
    if kenar_var == 0:
        return 0.0, None, 0.0

    if kenar_var < 4:
        return float((kenar_var / 4.0) * EKSIK_KENAR_CARPANI), None, 0.0

    # Her taraftan en uzun kenarı seç: çerçevenin baskın sınırı odur.
    en_uzun = [max(t, key=lambda k: k["uzunluk"]) for t in taraflar]
    y_ust = 0.5 * (en_uzun[0]["y1"] + en_uzun[0]["y2"])
    y_alt = 0.5 * (en_uzun[1]["y1"] + en_uzun[1]["y2"])
    x_sol = 0.5 * (en_uzun[2]["x1"] + en_uzun[2]["x2"])
    x_sag = 0.5 * (en_uzun[3]["x1"] + en_uzun[3]["x2"])
    genislik = max(0.0, x_sag - x_sol)
    yukseklik = max(0.0, y_alt - y_ust)
    alan_orani = float(genislik * yukseklik / float(max(1, H * W)))
    skor = float(_alan_faktoru(alan_orani))
    dikdortgen = (int(x_sol), int(y_ust), int(x_sag), int(y_alt))
    return skor, dikdortgen, alan_orani


def _cerceve_skoru_kontur(
    kenarlar: np.ndarray,
    H: int,
    W: int,
    yuz_merkez: tuple[float, float],
) -> tuple[float, float]:
    """
    Kenar haritasında yüzü içeren dörtgen kontur arar (kapalı çerçeve durumu).

    Kenar haritası morfolojik kapama ile birleştirilir, konturlar Douglas–Peucker
    ile köşelere indirgenir; dört köşeli, dışbükey, yüzü içeren ve alan bandına
    uyan adaylar dikdörtgenlik x dik-açı uyumu ile puanlanır.
    """
    cekirdek = np.ones((3, 3), np.uint8)
    kapali = cv2.morphologyEx(kenarlar, cv2.MORPH_CLOSE, cekirdek, iterations=2)
    konturlar, _ = cv2.findContours(kapali, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        return 0.0, 0.0
    konturlar = sorted(konturlar, key=cv2.contourArea, reverse=True)[:KONTUR_MAX_ADAY]

    kare_alani = float(max(1, H * W))
    en_iyi, en_iyi_alan = 0.0, 0.0
    for c in konturlar:
        alan = float(cv2.contourArea(c))
        oran = alan / kare_alani
        if not (CERCEVE_MIN_ALAN_ORAN <= oran <= CERCEVE_MAX_ALAN_ORAN):
            continue
        cevre = float(cv2.arcLength(c, True))
        if cevre <= 0.0:
            continue
        yaklasik = cv2.approxPolyDP(c, 0.02 * cevre, True)
        if len(yaklasik) != 4 or not cv2.isContourConvex(yaklasik):
            continue
        if cv2.pointPolygonTest(yaklasik, yuz_merkez, False) < 0:
            continue
        (_, (rw, rh), _) = cv2.minAreaRect(yaklasik)
        if rw * rh <= 1.0:
            continue
        dikdortgenlik = float(np.clip(alan / (rw * rh), 0.0, 1.0))

        koseler = yaklasik.reshape(-1, 2).astype(np.float64)
        uyumlar = []
        for i in range(4):
            a = koseler[(i - 1) % 4] - koseler[i]
            b = koseler[(i + 1) % 4] - koseler[i]
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if na < 1e-6 or nb < 1e-6:
                uyumlar.append(0.0)
                continue
            kosinus = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
            derece = float(np.degrees(np.arccos(kosinus)))
            uyumlar.append(max(0.0, 1.0 - abs(derece - 90.0) / KONTUR_DIK_ACI_TOLERANS))
        aci_uyum = float(np.mean(uyumlar))

        skor = dikdortgenlik * aci_uyum
        if skor > en_iyi:
            en_iyi, en_iyi_alan = skor, oran
    return float(en_iyi), float(en_iyi_alan)


@kanal_kaydet
class ScreenEdgeChannel(BaseChannel):
    """Ekran/kağıt çerçevesi ve düzlemsel sınır kanalı."""

    name = "ekran_kenari"
    requires_video = False
    default_weight = 1.2
    aciklama = (
        "Yüzü çevreleyen uzun, düz ve birbirine dik kenarları (cihaz çerçevesi, "
        "kağıt kenarı) ve çerçeve dışı dokusuz alanları arar."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        if not ctx.frames:
            return ChannelResult(name=self.name, confidence=0.0, error="kare yok")

        kare = ctx.primary
        bgr = kare.bgr
        H0, W0 = int(bgr.shape[0]), int(bgr.shape[1])

        # --- 1) ön işleme: hız için ölçekle, gürültüyü bastır ---------------
        olcek = 1.0
        calisma = bgr
        if max(H0, W0) > ISLEM_MAX_KENAR:
            olcek = ISLEM_MAX_KENAR / float(max(H0, W0))
            calisma = cv2.resize(bgr, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        g = calisma if calisma.ndim == 2 else gri(calisma)
        g = cv2.GaussianBlur(g, (ON_BULANIK_CEKIRDEK, ON_BULANIK_CEKIRDEK), ON_BULANIK_SIGMA)
        H, W = int(g.shape[0]), int(g.shape[1])
        kisa = max(1, min(H, W))

        # --- 2) yüz kutusu (çalışma ölçeğinde) ------------------------------
        yuz_var = kare.face_bbox is not None
        if yuz_var:
            fx, fy, fw, fh = kare.face_bbox
            yuz_kutu = (fx * olcek, fy * olcek, (fx + fw) * olcek, (fy + fh) * olcek)
            yuz_alan_orani = float(fw * fh) / float(max(1, H0 * W0))
        else:
            # Yüz yoksa kadraj merkezindeki varsayılan ilgi alanı kullanılır.
            yari = 0.15 * kisa
            yuz_kutu = (W / 2.0 - yari, H / 2.0 - yari, W / 2.0 + yari, H / 2.0 + yari)
            yuz_alan_orani = float((2 * yari) ** 2) / float(max(1, H * W))
        yuz_merkez = (0.5 * (yuz_kutu[0] + yuz_kutu[2]), 0.5 * (yuz_kutu[1] + yuz_kutu[3]))

        # --- 3) kenar haritası ve doğru parçaları ---------------------------
        kenarlar, canny_alt, canny_ust = _canny_otomatik(g)
        kenar_yogunlugu = float(np.mean(kenarlar > 0))
        parcalar = _cizgileri_cikar(kenarlar, kisa)
        birlesik = _cizgileri_birlestir(parcalar, BIRLESTIRME_MESAFE_ORAN * kisa)

        uzun_esik = UZUN_CIZGI_ORAN * kisa
        uzun_cizgiler = [k for k in birlesik if k["uzunluk"] >= uzun_esik]
        uzun_cizgi_sayisi = len(uzun_cizgiler)

        dik_cift_sayisi = 0
        for i in range(uzun_cizgi_sayisi):
            for j in range(i + 1, uzun_cizgi_sayisi):
                if abs(_aci_farki(uzun_cizgiler[i]["aci"], uzun_cizgiler[j]["aci"]) - 90.0) <= DIK_ACI_TOLERANS:
                    dik_cift_sayisi += 1

        # --- 4) çerçeve skoru: çizgi tabanlı ve kontur tabanlı en iyisi -----
        cizgi_skoru, dikdortgen, cizgi_alan = _cerceve_skoru_cizgi(uzun_cizgiler, H, W, yuz_kutu)
        if kenar_yogunlugu <= 0.25:  # aşırı kenarda kontur araması hem anlamsız hem pahalı
            kontur_skoru, kontur_alan = _cerceve_skoru_kontur(kenarlar, H, W, yuz_merkez)
        else:
            kontur_skoru, kontur_alan = 0.0, 0.0
        cerceve_skoru = float(max(cizgi_skoru, kontur_skoru))
        cerceve_alan_orani = cizgi_alan if cizgi_skoru >= kontur_skoru else kontur_alan

        # --- 5) düz (dokusuz) alan payı — yüz bölgesi hariç ------------------
        izgara = cv2.resize((kenarlar > 0).astype(np.float32), (IZGARA, IZGARA), interpolation=cv2.INTER_AREA)
        maske = np.ones((IZGARA, IZGARA), dtype=bool)
        bx0 = int(np.floor(yuz_kutu[0] / W * IZGARA))
        by0 = int(np.floor(yuz_kutu[1] / H * IZGARA))
        bx1 = int(np.ceil(yuz_kutu[2] / W * IZGARA))
        by1 = int(np.ceil(yuz_kutu[3] / H * IZGARA))
        maske[max(0, by0) : max(0, by1), max(0, bx0) : max(0, bx1)] = False
        gecerli = izgara[maske]
        duz_alan_orani = float(np.mean(gecerli < DUZ_BLOK_KENAR_ESIGI)) if gecerli.size else 0.0

        # --- 6) skor füzyonu -------------------------------------------------
        dik_bilesen = sigmoid_esik(dik_cift_sayisi, DIK_CIFT_ESIK, DIK_CIFT_KESKINLIK)
        uzun_bilesen = sigmoid_esik(uzun_cizgi_sayisi, UZUN_CIZGI_ESIK, UZUN_CIZGI_KESKINLIK)
        duz_bilesen = sigmoid_esik(duz_alan_orani, DUZ_ALAN_ESIK, DUZ_ALAN_KESKINLIK)
        ham_skor = (
            AGIRLIK_CERCEVE * cerceve_skoru
            + AGIRLIK_DIK_CIFT * dik_bilesen
            + AGIRLIK_UZUN_CIZGI * uzun_bilesen
            + AGIRLIK_DUZ_ALAN * duz_bilesen
        )
        attack_score = sigmoid_esik(ham_skor, BIRLESIK_ESIK, BIRLESIK_KESKINLIK)

        # --- 7) güven --------------------------------------------------------
        guven = GUVEN_TABAN if yuz_var else GUVEN_YUZ_YOK
        karmasik_arka_plan = kenar_yogunlugu > KARMASIK_KENAR_YOGUNLUGU
        if min(H0, W0) < COK_KUCUK_GORUNTU_KENAR:
            guven *= COK_KUCUK_GORUNTU_CARPANI
        elif min(H0, W0) < KUCUK_GORUNTU_KENAR:
            guven *= KUCUK_GORUNTU_CARPANI
        if karmasik_arka_plan:
            guven *= KARMASIK_CARPANI
        elif kenar_yogunlugu < BOS_KENAR_YOGUNLUGU:
            guven *= BOS_CARPANI
        guven = float(np.clip(guven, 0.0, 1.0))

        # --- 8) kanıt --------------------------------------------------------
        kanit: list[str] = []
        if cerceve_skoru >= 0.5:
            kanit.append(
                f"Yüzü çevreleyen dikdörtgen çerçeve adayı bulundu "
                f"(çerçeve skoru {cerceve_skoru:.2f}, kadrajın %{cerceve_alan_orani * 100:.0f}'i)."
            )
        else:
            kanit.append(
                f"Yüzü kutulayan tam çerçeve bulunamadı (çerçeve skoru {cerceve_skoru:.2f}, "
                f"uzun kenar {uzun_cizgi_sayisi}, dik çift {dik_cift_sayisi})."
            )
        if uzun_cizgi_sayisi >= 2 or dik_cift_sayisi >= 1:
            kanit.append(
                f"{uzun_cizgi_sayisi} adet uzun düz kenar (>{uzun_esik:.0f} px) ve "
                f"{dik_cift_sayisi} dik kenar çifti ölçüldü."
            )
        if duz_alan_orani >= DUZ_ALAN_ESIK:
            kanit.append(
                f"Yüz dışı alanın %{duz_alan_orani * 100:.0f}'i dokusuz — taşıyıcı çevresi düz yüzeyle uyumlu."
            )
        if karmasik_arka_plan:
            kanit.append(
                f"Arka plan kenar yoğunluğu yüksek (%{kenar_yogunlugu * 100:.1f}): mimari çizgiler "
                f"yanlış pozitif üretebilir, güven düşürüldü."
            )
        elif not yuz_var:
            kanit.append("Yüz kutusu yok; çerçeve-yüz ilişkisi kurulamadı, güven yarıya indirildi.")
        kanit = kanit[:3]

        # --- 9) ısı haritası: tespit edilen kenarlar ------------------------
        maske_img = np.zeros((H, W), dtype=np.float32)
        kalinlik = max(2, int(round(0.006 * kisa)))
        for k in birlesik:
            agirlik = 1.0 if k["uzunluk"] >= uzun_esik else 0.45
            cv2.line(
                maske_img,
                (int(k["x1"]), int(k["y1"])),
                (int(k["x2"]), int(k["y2"])),
                float(agirlik),
                kalinlik,
                lineType=cv2.LINE_AA,
            )
        if dikdortgen is not None:
            cv2.rectangle(maske_img, dikdortgen[:2], dikdortgen[2:], 1.0, kalinlik + 2)
        if maske_img.shape != (H0, W0):
            maske_img = cv2.resize(maske_img, (W0, H0), interpolation=cv2.INTER_LINEAR)
        bulanik_cekirdek = int(max(3, (0.01 * min(H0, W0)) // 2 * 2 + 1))
        maske_img = cv2.GaussianBlur(maske_img, (bulanik_cekirdek, bulanik_cekirdek), 0)
        en_buyuk = float(maske_img.max())
        if en_buyuk > 1e-6:
            maske_img = maske_img / en_buyuk
        isi_haritasi = np.clip(maske_img, 0.0, 1.0).astype(np.float32)

        return ChannelResult(
            name=self.name,
            attack_score=attack_score,
            confidence=guven,
            evidence=kanit,
            metrics={
                "uzun_cizgi_sayisi": float(uzun_cizgi_sayisi),
                "dik_cift_sayisi": float(dik_cift_sayisi),
                "cerceve_skoru": float(cerceve_skoru),
                "cerceve_alan_orani": float(cerceve_alan_orani),
                "duz_alan_orani": float(duz_alan_orani),
                "yuz_alan_orani": float(yuz_alan_orani),
                "toplam_cizgi_parcasi": float(len(parcalar)),
                "birlesik_cizgi_sayisi": float(len(birlesik)),
                "kenar_yogunlugu": float(kenar_yogunlugu),
                "cizgi_cerceve_skoru": float(cizgi_skoru),
                "kontur_cerceve_skoru": float(kontur_skoru),
                "dik_bilesen": float(dik_bilesen),
                "uzun_bilesen": float(uzun_bilesen),
                "duz_bilesen": float(duz_bilesen),
                "ham_skor": float(ham_skor),
                "canny_alt_esik": float(canny_alt),
                "canny_ust_esik": float(canny_ust),
                "calisma_olcegi": float(olcek),
                "yuz_bulundu": 1.0 if yuz_var else 0.0,
            },
            heatmap=isi_haritasi,
            attack_hint=SALDIRI_EKRAN_REPLAY,
        )
