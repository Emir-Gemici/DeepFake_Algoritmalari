"""Video kanalları (rppg, zamansal) ve FastAPI servisinin öz-testi."""

import os
import sys

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pad.channels  # noqa: E402,F401  (kanal kayıtlarını tetikler)
from pad.base import kanal_olustur  # noqa: E402
from pad.types import AnalysisContext, Frame  # noqa: E402

H = W = 400
FPS = 25.0
BBOX = (W // 2 - 110, H // 2 - 130, 220, 260)


def canli_video(n=75, bpm=72.0):
    """Yüz bölgesine bpm'lik yeşil kanal modülasyonu eklenmiş 'canlı' video."""
    rng = np.random.default_rng(3)
    kareler = []
    x, y, w, h = BBOX
    for i in range(n):
        img = np.full((H, W, 3), (60, 55, 50), np.float32)
        cv2.ellipse(img, (W // 2, H // 2), (110, 135), 0, 0, 360, (150, 165, 195), -1)
        # kalp atışı: yeşil kanalda küçük periyodik değişim (~%1.5)
        faz = 2 * np.pi * bpm / 60.0 * (i / FPS)
        img[y:y + h, x:x + w, 1] *= (1.0 + 0.015 * np.sin(faz))
        img += rng.normal(0, 3, (H, W, 3))
        kareler.append(Frame(bgr=np.clip(img, 0, 255).astype(np.uint8),
                             index=i, ts=i / FPS, face_bbox=BBOX))
    return AnalysisContext(frames=kareler, fps=FPS, kaynak="canli.mp4", meta={"tur": "video"})


def duz_replay_video(n=75):
    """Tüm kareyi kaydırarak üretilen düzlemsel (replay benzeri) video."""
    rng = np.random.default_rng(9)
    taban = np.full((H, W, 3), (60, 55, 50), np.uint8)
    cv2.ellipse(taban, (W // 2, H // 2), (110, 135), 0, 0, 360, (150, 165, 195), -1)
    # ekran ızgarası
    xx = np.arange(W)
    taban = (taban.astype(np.float32) * (0.85 + 0.15 * np.sin(2 * np.pi * xx / 3.0))[None, :, None])
    taban = np.clip(taban, 0, 255).astype(np.uint8)
    kareler = []
    for i in range(n):
        dx = int(6 * np.sin(i / 8.0))
        dy = int(3 * np.cos(i / 8.0))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        k = cv2.warpAffine(taban, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        k = (k.astype(np.float32) + rng.normal(0, 2, (H, W, 3)))
        kareler.append(Frame(bgr=np.clip(k, 0, 255).astype(np.uint8),
                             index=i, ts=i / FPS, face_bbox=BBOX))
    return AnalysisContext(frames=kareler, fps=FPS, kaynak="replay.mp4", meta={"tur": "video"})


def test_video():
    print("=== VIDEO KANALLARI ===")
    canli = canli_video()
    replay = duz_replay_video()
    for ad in ["rppg", "zamansal"]:
        c = kanal_olustur(ad)
        rc = c.analyze(canli)
        rr = c.analyze(replay)
        print(f"\n[{ad}]")
        print(f"  canlı  : skor={rc.attack_score:.2f} güven={rc.confidence:.2f} "
              f"metrik={ {k: round(v, 2) for k, v in list(rc.metrics.items())[:4]} }")
        if rc.evidence:
            print(f"           {rc.evidence[0]}")
        print(f"  replay : skor={rr.attack_score:.2f} güven={rr.confidence:.2f}")
        if rr.evidence:
            print(f"           {rr.evidence[0]}")
        if rc.error:
            print("  canlı HATA:", rc.error)
        if rr.error:
            print("  replay HATA:", rr.error)


def test_api():
    print("\n=== FASTAPI SERVİSİ ===")
    from fastapi.testclient import TestClient

    from service.app import app

    istemci = TestClient(app)
    s = istemci.get("/saglik").json()
    print("  /saglik :", s["durum"], "| model", s["model_surumu"], "|", len(s["kanallar"]), "kanal")
    sz = istemci.get("/sozlesme").json()
    print("  /sozlesme: örnek alanları =", len(sz["ornek"]), "adet")

    # görüntüyü base64 ile gönder
    import base64

    yol = "data/eval/saldiri/s000_ekran_replay.png"
    if os.path.exists(yol):
        with open(yol, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        # 1) base64 JSON ucu
        r = istemci.post("/analiz_base64",
                         json={"base64": b64, "dosya_adi": "s.png", "isi_haritasi": True})
        j = r.json()
        print(f"  /analiz_base64: durum={r.status_code} risk={j.get('risk_skoru')} "
              f"karar={j.get('karar')} saldırı={j.get('saldiri_turu')}")
        print(f"                  ısı haritası base64 var mı: {'isi_haritasi_png_base64' in j}")
        print(f"                  sözleşme alanları: {sorted(k for k in j if k!='isi_haritasi_png_base64')[:6]} ...")
        # 2) multipart dosya ucu
        with open(yol, "rb") as f:
            rf = istemci.post("/analiz", files={"dosya": ("s.png", f, "image/png")})
        jf = rf.json()
        print(f"  /analiz (dosya): durum={rf.status_code} risk={jf.get('risk_skoru')} "
              f"karar={jf.get('karar')}")


if __name__ == "__main__":
    test_video()
    test_api()
    print("\nTÜM TESTLER TAMAM.")
