"""Paylaşılan sentetik test fikstürleri (deterministik, ağ/veri seti bağımsız)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pad.io_utils import yuz_bul
from pad.types import AnalysisContext, Frame
from tools.kalibre_deepfake import (
    buyutme,
    deepfake_video,
    dokulu_taban,
    gercek_video,
    jpeg,
    kamera_benzeri,
    yuz_degistir,
)


def _bbox_veya_varsayilan(img: np.ndarray) -> tuple[int, int, int, int]:
    b = yuz_bul(img)
    if b is not None:
        return b
    h, w = img.shape[:2]
    return (int(w * 0.25), int(h * 0.20), int(w * 0.50), int(h * 0.62))


def _ekran_replay_uret(base: np.ndarray) -> np.ndarray:
    h, w = base.shape[:2]
    img = base.astype(float)
    xx = np.arange(w)
    grid = 0.82 + 0.18 * np.sin(2 * np.pi * xx / 3.0)
    img *= grid[None, :, None]
    img = cv2.resize(cv2.resize(img.astype(np.uint8), (w // 2, h // 2)), (w, h)).astype(float)
    img = cv2.GaussianBlur(img, (0, 0), 1.1)
    ov = np.zeros((h, w), float)
    cv2.circle(ov, (int(w * 0.31), int(h * 0.29)), int(min(h, w) * 0.18), 1, -1)
    ov = cv2.GaussianBlur(ov, (0, 0), 40)
    img += ov[..., None] * 70
    img = 40 + img * 0.72
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (20, 10), (w - 20, h - 10), (30, 30, 30), 6)
    return img


@pytest.fixture(scope="session")
def pad_real_image() -> np.ndarray:
    h = w = 480
    r = np.random.default_rng(1)
    img = np.full((h, w, 3), (180, 150, 130), np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (150, 190), 0, 0, 360, (200, 170, 150), -1)
    cv2.circle(img, (w // 2 - 55, h // 2 - 40), 18, (60, 50, 45), -1)
    cv2.circle(img, (w // 2 + 55, h // 2 - 40), 18, (60, 50, 45), -1)
    cv2.ellipse(img, (w // 2, h // 2 + 60), (60, 30), 0, 0, 180, (120, 90, 80), 3)
    n = r.normal(0, 14, (h, w, 3))
    return np.clip(img.astype(float) + n, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def pad_replay_image(pad_real_image: np.ndarray) -> np.ndarray:
    return _ekran_replay_uret(pad_real_image)


@pytest.fixture(scope="session")
def pad_real_ctx(pad_real_image: np.ndarray) -> AnalysisContext:
    return AnalysisContext(
        frames=[Frame(bgr=pad_real_image, face_bbox=_bbox_veya_varsayilan(pad_real_image))],
        fps=0.0,
        kaynak="gercek.png",
    )


@pytest.fixture(scope="session")
def pad_replay_ctx(pad_replay_image: np.ndarray) -> AnalysisContext:
    return AnalysisContext(
        frames=[Frame(bgr=pad_replay_image, face_bbox=_bbox_veya_varsayilan(pad_replay_image))],
        fps=0.0,
        kaynak="replay.png",
    )


@pytest.fixture(scope="session")
def camera_clean_image() -> np.ndarray:
    return kamera_benzeri(dokulu_taban(101))


@pytest.fixture(scope="session")
def camera_clean_ctx(camera_clean_image: np.ndarray) -> AnalysisContext:
    return AnalysisContext(
        frames=[Frame(bgr=camera_clean_image, face_bbox=_bbox_veya_varsayilan(camera_clean_image))],
        fps=0.0,
        kaynak="kamera_temiz.png",
    )


@pytest.fixture(scope="session")
def face_swap_image(camera_clean_image: np.ndarray) -> np.ndarray:
    bbox = _bbox_veya_varsayilan(camera_clean_image)
    kaynak = dokulu_taban(77)
    return yuz_degistir(camera_clean_image, kaynak, bbox)


@pytest.fixture(scope="session")
def face_swap_ctx(face_swap_image: np.ndarray) -> AnalysisContext:
    return AnalysisContext(
        frames=[Frame(bgr=face_swap_image, face_bbox=_bbox_veya_varsayilan(face_swap_image))],
        fps=0.0,
        kaynak="yuz_degistirme.png",
    )


@pytest.fixture(scope="session")
def upscaled_2x_ctx(camera_clean_image: np.ndarray) -> AnalysisContext:
    img = buyutme(camera_clean_image, 2, cv2.INTER_NEAREST)
    return AnalysisContext(
        frames=[Frame(bgr=img, face_bbox=_bbox_veya_varsayilan(img))],
        fps=0.0,
        kaynak="buyutme_2x.png",
    )


@pytest.fixture(scope="session")
def forensic_base_image() -> np.ndarray:
    h = w = 512
    r = np.random.default_rng(1)
    img = np.full((h, w, 3), (150, 168, 196), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img *= (0.8 + 0.4 * (1 - xx / w))[..., None]
    for olcek, g in [(1, 26), (2, 17), (4, 10), (8, 6)]:
        kaba = r.normal(0, 1, (max(1, h // olcek), max(1, w // olcek))).astype(np.float32)
        img += g * cv2.resize(kaba, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    cv2.circle(img, (w // 2 - 60, h // 2 - 50), 20, (50, 45, 42), -1)
    cv2.circle(img, (w // 2 + 60, h // 2 - 50), 20, (50, 45, 42), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def png_bytes_replay(pad_replay_image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", pad_replay_image)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="session")
def png_bytes_clean(camera_clean_image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", jpeg(camera_clean_image, 95))
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="session")
def live_rppg_video_ctx() -> AnalysisContext:
    h = w = 400
    fps = 25.0
    bbox = (w // 2 - 110, h // 2 - 130, 220, 260)
    rng = np.random.default_rng(3)
    x, y, bw, bh = bbox
    kareler = []
    for i in range(75):
        img = np.full((h, w, 3), (60, 55, 50), np.float32)
        cv2.ellipse(img, (w // 2, h // 2), (110, 135), 0, 0, 360, (150, 165, 195), -1)
        faz = 2 * np.pi * 72.0 / 60.0 * (i / fps)
        img[y : y + bh, x : x + bw, 1] *= 1.0 + 0.015 * np.sin(faz)
        img += rng.normal(0, 3, (h, w, 3))
        kareler.append(
            Frame(bgr=np.clip(img, 0, 255).astype(np.uint8), index=i, ts=i / fps, face_bbox=bbox)
        )
    return AnalysisContext(frames=kareler, fps=fps, kaynak="canli.mp4", meta={"tur": "video"})


@pytest.fixture(scope="session")
def planar_replay_video_ctx() -> AnalysisContext:
    h = w = 400
    fps = 25.0
    bbox = (w // 2 - 110, h // 2 - 130, 220, 260)
    rng = np.random.default_rng(9)
    taban = np.full((h, w, 3), (60, 55, 50), np.uint8)
    cv2.ellipse(taban, (w // 2, h // 2), (110, 135), 0, 0, 360, (150, 165, 195), -1)
    xx = np.arange(w)
    taban = taban.astype(np.float32) * (0.85 + 0.15 * np.sin(2 * np.pi * xx / 3.0))[None, :, None]
    taban = np.clip(taban, 0, 255).astype(np.uint8)
    kareler = []
    for i in range(75):
        dx = int(6 * np.sin(i / 8.0))
        dy = int(3 * np.cos(i / 8.0))
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        k = cv2.warpAffine(taban, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        k = k.astype(np.float32) + rng.normal(0, 2, (h, w, 3))
        kareler.append(
            Frame(bgr=np.clip(k, 0, 255).astype(np.uint8), index=i, ts=i / fps, face_bbox=bbox)
        )
    return AnalysisContext(frames=kareler, fps=fps, kaynak="replay.mp4", meta={"tur": "video"})


@pytest.fixture(scope="session")
def real_deepfake_video_ctx() -> AnalysisContext:
    return gercek_video(n=24, seed=5)


@pytest.fixture(scope="session")
def fake_deepfake_video_ctx() -> AnalysisContext:
    return deepfake_video(n=24, seed=5)
