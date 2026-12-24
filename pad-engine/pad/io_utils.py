"""Görüntü/video yükleme, yüz tespiti ve yardımcı işlevler."""

from __future__ import annotations

import base64
import os
from functools import lru_cache

import cv2
import numpy as np

from .types import AnalysisContext, Frame

VIDEO_UZANTILARI = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@lru_cache(maxsize=1)
def _yuz_dedektoru() -> cv2.CascadeClassifier | None:
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    data_mod = getattr(cv2, "data", None)
    haarcascades = getattr(data_mod, "haarcascades", None) if data_mod is not None else None
    if cascade_cls is None or not haarcascades:
        return None
    yol = os.path.join(haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.exists(yol):
        return None
    dedektor = cascade_cls(yol)
    if dedektor.empty():
        return None
    return dedektor


def yuz_bul(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """En büyük yüzü döndürür. Bulamazsa None."""
    if bgr is None or bgr.size == 0 or bgr.ndim < 2:
        return None
    h, w = bgr.shape[:2]
    if min(h, w) < 48:
        return None
    dedektor = _yuz_dedektoru()
    if dedektor is None:
        return None
    gri_goruntu = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    gri_goruntu = cv2.equalizeHist(gri_goruntu)
    olcek = 1.0
    if max(gri_goruntu.shape) > 640:  # hız için küçült
        olcek = 640.0 / max(gri_goruntu.shape)
        gri_goruntu = cv2.resize(gri_goruntu, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    yuzler = dedektor.detectMultiScale(
        gri_goruntu, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48)
    )
    if len(yuzler) == 0:
        return None
    x, y, fw, fh = max(yuzler, key=lambda r: int(r[2]) * int(r[3]))
    if olcek != 1.0:
        x, y, fw, fh = (int(v / olcek) for v in (x, y, fw, fh))
    return int(x), int(y), int(fw), int(fh)


def goruntu_yukle(yol: str) -> Frame:
    bgr = cv2.imread(yol, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"görüntü okunamadı: {yol}")
    return Frame(bgr=bgr, index=0, ts=0.0, face_bbox=yuz_bul(bgr))


def video_yukle(yol: str, max_kare: int = 60, atlama: int = 1) -> tuple[list[Frame], float]:
    cap = cv2.VideoCapture(yol)
    if not cap.isOpened():
        raise FileNotFoundError(f"video açılamadı: {yol}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    kareler: list[Frame] = []
    i = 0
    try:
        while len(kareler) < max_kare:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % max(1, atlama) == 0:
                kareler.append(Frame(bgr=bgr, index=i, ts=i / fps))
            i += 1
    finally:
        cap.release()
    if not kareler:
        raise ValueError(f"videodan kare okunamadı: {yol}")
    # Yüz tespiti pahalı: ilk karede ara, sonrakilerde aynı kutuyu kullan.
    bbox = yuz_bul(kareler[0].bgr)
    if bbox is None and len(kareler) > 2:
        bbox = yuz_bul(kareler[len(kareler) // 2].bgr)
    for f in kareler:
        f.face_bbox = bbox
    return kareler, fps / max(1, atlama)


def baglam_olustur(yol: str, max_kare: int = 60, atlama: int = 1) -> AnalysisContext:
    uzanti = os.path.splitext(yol)[1].lower()
    if uzanti in VIDEO_UZANTILARI:
        kareler, fps = video_yukle(yol, max_kare=max_kare, atlama=atlama)
        return AnalysisContext(frames=kareler, fps=fps, kaynak=yol, meta={"tur": "video"})
    if uzanti in GORUNTU_UZANTILARI:
        return AnalysisContext(frames=[goruntu_yukle(yol)], fps=0.0, kaynak=yol, meta={"tur": "goruntu"})
    raise ValueError(f"desteklenmeyen dosya türü: {uzanti}")


def baglam_bytes(veri: bytes, dosya_adi: str = "yukleme") -> AnalysisContext:
    """Bellekteki görüntü baytlarından tek kareli bağlam üretir (API için)."""
    if not veri:
        raise ValueError("boş görüntü verisi")
    dizi = np.frombuffer(veri, dtype=np.uint8)
    bgr = cv2.imdecode(dizi, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("görüntü çözülemedi")
    kare = Frame(bgr=bgr, index=0, ts=0.0, face_bbox=yuz_bul(bgr))
    return AnalysisContext(frames=[kare], fps=0.0, kaynak=dosya_adi, meta={"tur": "goruntu"})


# --- yardımcılar -----------------------------------------------------------
def gri(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def normalize01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-9:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


def sigmoid_esik(deger: float, esik: float, keskinlik: float) -> float:
    """
    Ölçümü 0..1 saldırı skoruna çevirir.

    `esik` değerinde 0.5 verir; `keskinlik` büyüdükçe geçiş sertleşir.
    Kanallar arasında tutarlı bir skor ölçeği sağlamak için hepsi bunu kullanır.
    """
    z = (float(deger) - float(esik)) * float(keskinlik)
    z = float(np.clip(z, -60.0, 60.0))
    return float(1.0 / (1.0 + np.exp(-z)))


def png_base64(bgr: np.ndarray) -> str:
    ok, tampon = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("PNG kodlanamadı")
    return base64.b64encode(tampon.tobytes()).decode("ascii")
