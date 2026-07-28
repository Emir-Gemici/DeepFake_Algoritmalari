"""Kart 4/5/6 kanallarının öz-testi: dct_jpeg, wavelet, residual.

Sentetik pozitif/negatif çiftlerle skorun doğru yönde ayrıştığını doğrular.
"""

import os
import sys

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pad.channels  # noqa: E402,F401
from pad.channels.dct_jpeg import DctJpegChannel  # noqa: E402
from pad.channels.residual import ResidualChannel  # noqa: E402
from pad.channels.wavelet import WaveletChannel  # noqa: E402
from pad.types import AnalysisContext, Frame  # noqa: E402

H = W = 512
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ctx(img, kaynak="ornek.jpg"):
    b = (W // 2 - 130, H // 2 - 160, 260, 320)
    return AnalysisContext(frames=[Frame(bgr=img, face_bbox=b)], fps=0.0, kaynak=kaynak)


def dokulu(seed=1):
    """Mikro dokulu 'gerçek' taban görüntü."""
    r = np.random.default_rng(seed)
    img = np.full((H, W, 3), (150, 168, 196), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img *= (0.8 + 0.4 * (1 - xx / W))[..., None]
    for olcek, g in [(1, 26), (2, 17), (4, 10), (8, 6)]:
        kaba = r.normal(0, 1, (max(1, H // olcek), max(1, W // olcek))).astype(np.float32)
        img += g * cv2.resize(kaba, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    cv2.circle(img, (W // 2 - 60, H // 2 - 50), 20, (50, 45, 42), -1)
    cv2.circle(img, (W // 2 + 60, H // 2 - 50), 20, (50, 45, 42), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def jpeg_kodla(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def cift_jpeg(img):
    return jpeg_kodla(jpeg_kodla(img, 90), 40)


def bolgesel_tutarsiz(img):
    """Bir bölgeyi ayrı ve çok daha sert sıkıştırıp geri yapıştır (yama izi)."""
    out = jpeg_kodla(img, 92).copy()
    y0, y1, x0, x1 = 150, 330, 150, 330
    yama = jpeg_kodla(out[y0:y1, x0:x1], 18)
    out[y0:y1, x0:x1] = yama
    return out


def yumusatilmis(img):
    return cv2.GaussianBlur(img, (0, 0), 2.2)


def izgarali(img):
    """Yapay çizgi ızgarası: yön histogramında yığılma yapar."""
    xx = np.arange(W)
    g = (0.86 + 0.14 * np.sin(2 * np.pi * xx / 4.0))[None, :, None]
    return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


def calistir(kanal, img, kaynak="ornek.jpg"):
    r = kanal.analyze(ctx(img, kaynak))
    return r


def satir(ad, r):
    hata = f"  HATA={r.error}" if r.error else ""
    return f"    {ad:26s} skor={r.attack_score:.3f} güven={r.confidence:.2f}{hata}"


def main():
    taban = dokulu(1)
    print("=" * 74)
    print("  KART 4 — dct_jpeg")
    print("=" * 74)
    k = DctJpegChannel()
    tek = calistir(k, jpeg_kodla(taban, 95))
    cift = calistir(k, cift_jpeg(taban))
    yama = calistir(k, bolgesel_tutarsiz(taban))
    print(satir("tek JPEG q95 (negatif)", tek))
    print(satir("çift JPEG q90->q40", cift))
    print(satir("bölgesel yama q18 (pozitif)", yama))
    for ad, r in [("tek", tek), ("çift", cift), ("yama", yama)]:
        m = r.metrics
        print(f"      {ad:5s} bolgesel_tutarsizlik="
              f"{m.get('bolgesel_tutarsizlik', float('nan')):.3f}  "
              f"double_jpeg={m.get('double_jpeg_skoru', float('nan')):.3f}  "
              f"sifir_kuant={m.get('sifir_kuantize_oran', float('nan')):.3f}")
    print(f"    -> yama-tek delta = {yama.attack_score - tek.attack_score:+.3f}")
    if tek.evidence:
        print(f"    kanıt(tek):  {tek.evidence[0][:100]}")
    if yama.evidence:
        print(f"    kanıt(yama): {yama.evidence[0][:100]}")

    print()
    print("=" * 74)
    print("  KART 5 — wavelet")
    print("=" * 74)
    k = WaveletChannel()
    dok = calistir(k, taban)
    yum = calistir(k, yumusatilmis(taban))
    izg = calistir(k, izgarali(taban))
    print(satir("dokulu (negatif)", dok))
    print(satir("yumuşatılmış (pozitif)", yum))
    print(satir("ızgaralı", izg))
    for ad, r in [("dokulu", dok), ("yumuşak", yum), ("ızgara", izg)]:
        m = r.metrics
        print(f"      {ad:8s} detay/LL={m.get('detay_enerji_orani', float('nan')):.4f}  "
              f"hh_kurt={m.get('hh_kurtosis', float('nan')):.2f}  "
              f"yon_asim={m.get('yon_asimetrisi', float('nan')):.3f}")
    print(f"    -> yumuşak-dokulu delta = {yum.attack_score - dok.attack_score:+.3f}")
    print(f"    heatmap şekli: {None if dok.heatmap is None else dok.heatmap.shape} "
          f"(kare {taban.shape[:2]})")
    if yum.evidence:
        print(f"    kanıt(yumuşak): {yum.evidence[0][:100]}")

    print()
    print("=" * 74)
    print("  KART 6 — residual")
    print("=" * 74)
    k = ResidualChannel()
    dok = calistir(k, taban)
    yum = calistir(k, yumusatilmis(taban))
    izg = calistir(k, izgarali(taban))
    print(satir("gürültülü/dokulu (negatif)", dok))
    print(satir("yumuşatılmış (pozitif)", yum))
    print(satir("ızgaralı (pozitif)", izg))
    for ad, r in [("dokulu", dok), ("yumuşak", yum), ("ızgara", izg)]:
        m = r.metrics
        print(f"      {ad:8s} var={m.get('residual_varyans', float('nan')):.2f}  "
              f"K_R={m.get('residual_kurtosis', float('nan')):.2f}  "
              f"H_R={m.get('residual_entropi', float('nan')):.3f}  "
              f"grad_yon_ent={m.get('gradyan_entropisi', float('nan')):.3f}")
    print(f"    -> yumuşak-dokulu delta = {yum.attack_score - dok.attack_score:+.3f}")
    print(f"    -> ızgara-dokulu  delta = {izg.attack_score - dok.attack_score:+.3f}")
    if izg.evidence:
        print(f"    kanıt(ızgara): {izg.evidence[0][:100]}")

    # formül doğruluğu: normal gürültüde kurtosis ~3
    print()
    print("  Formül kontrolü (saf normal gürültü, beklenen K_R≈3):")
    r = np.random.default_rng(0)
    gur = np.clip(128 + r.normal(0, 12, (H, W, 3)), 0, 255).astype(np.uint8)
    rg = calistir(ResidualChannel(), gur)
    print(f"    K_R={rg.metrics.get('residual_kurtosis', float('nan')):.2f}  "
          f"H_R={rg.metrics.get('residual_entropi', float('nan')):.3f}  "
          f"var={rg.metrics.get('residual_varyans', float('nan')):.2f}")

    print()
    print("  GERÇEK ÖRNEKLER (data/eval):")
    for ad, yol in [("gerçek", "data/eval/gercek/g000.png"),
                    ("replay", "data/eval/saldiri/s000_ekran_replay.png")]:
        p = os.path.join(KOK, yol)
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        for knl in (DctJpegChannel(), WaveletChannel(), ResidualChannel()):
            r = knl.analyze(ctx(img, yol))
            print(f"    {ad:7s} {knl.name:10s} skor={r.attack_score:.3f} güven={r.confidence:.2f}")


if __name__ == "__main__":
    main()
