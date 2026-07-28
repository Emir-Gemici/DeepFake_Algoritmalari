"""Kanal öz-testi: sentetik gerçek vs ekran-replay görüntüsünde skor ayrımı."""

import os
import sys

import cv2
import numpy as np

try:  # Windows konsolu cp1254; Türkçe/özel karakterler için UTF-8'e geç
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pad.channels  # noqa: E402,F401  (kanal kayıtlarını tetikler)
from pad.base import kanal_olustur, kayitli_kanallar  # noqa: E402
from pad.io_utils import yuz_bul  # noqa: E402
from pad.types import AnalysisContext, Frame  # noqa: E402

H, W = 480, 480
CIKTI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(CIKTI, exist_ok=True)


def yuz_benzeri(seed=1):
    r = np.random.default_rng(seed)
    img = np.full((H, W, 3), (180, 150, 130), np.uint8)
    cv2.ellipse(img, (W // 2, H // 2), (150, 190), 0, 0, 360, (200, 170, 150), -1)
    cv2.circle(img, (W // 2 - 55, H // 2 - 40), 18, (60, 50, 45), -1)
    cv2.circle(img, (W // 2 + 55, H // 2 - 40), 18, (60, 50, 45), -1)
    cv2.ellipse(img, (W // 2, H // 2 + 60), (60, 30), 0, 0, 180, (120, 90, 80), 3)
    n = r.normal(0, 14, (H, W, 3))
    return np.clip(img.astype(float) + n, 0, 255).astype(np.uint8)


def ekran_replay(base):
    img = base.astype(float)
    xx = np.arange(W)
    grid = 0.82 + 0.18 * np.sin(2 * np.pi * xx / 3.0)  # ~3 px ekran ızgarası
    img *= grid[None, :, None]
    img = cv2.resize(cv2.resize(img.astype(np.uint8), (W // 2, H // 2)), (W, H)).astype(float)
    img = cv2.GaussianBlur(img, (0, 0), 1.1)
    ov = np.zeros((H, W), float)
    cv2.circle(ov, (150, 140), 90, 1, -1)
    ov = cv2.GaussianBlur(ov, (0, 0), 40)
    img += ov[..., None] * 70
    img = 40 + img * 0.72
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (20, 10), (W - 20, H - 10), (30, 30, 30), 6)
    return img


def bbox(img):
    b = yuz_bul(img)
    return b if b else (W // 2 - 160, H // 2 - 190, 320, 380)


def ctx(img):
    return AnalysisContext(frames=[Frame(bgr=img, face_bbox=bbox(img))], fps=0.0, kaynak="ornek.png")


def main():
    base = yuz_benzeri(1)
    gercek, saldiri = base, ekran_replay(base)
    cv2.imwrite(os.path.join(CIKTI, "ornek_gercek.png"), gercek)
    cv2.imwrite(os.path.join(CIKTI, "ornek_saldiri.png"), saldiri)

    print(f"{'kanal':14s} | gercek s/c  | saldiri s/c | delta   | durum")
    print("-" * 70)
    for k in kayitli_kanallar():
        c = kanal_olustur(k)
        if c.requires_video:
            print(f"{k:14s} | (video kanalı — tek karede atlanır)")
            continue
        rg = c.analyze(ctx(gercek))
        rs = c.analyze(ctx(saldiri))
        d = rs.attack_score - rg.attack_score
        durum = "OK" if d > 0.05 else ("~duz" if abs(d) <= 0.05 else "TERS!")
        print(
            f"{k:14s} | {rg.attack_score:.2f}/{rg.confidence:.2f}  | "
            f"{rs.attack_score:.2f}/{rs.confidence:.2f} | {d:+.2f}  | {durum}"
        )
        if rg.error:
            print("    gercek HATA:", rg.error)
        if rs.error:
            print("    saldiri HATA:", rs.error)
        if rs.evidence:
            print("    kanit:", rs.evidence[0])


if __name__ == "__main__":
    main()
