"""Kenar durumları: bozuk görüntü, yüzsüz kare, düşük çözünürlük, tek kare video, güven=0."""

from __future__ import annotations

import numpy as np
import pytest

import pad.channels  # noqa: F401
from pad import fusion
from pad.base import BaseChannel, kanal_olustur, kayitli_kanallar
from pad.deepfake import DeepfakeSuzgeci
from pad.engine import PadEngine
from pad.io_utils import baglam_bytes, baglam_olustur, yuz_bul
from pad.types import KARAR_KABUL, AnalysisContext, ChannelResult, Frame


def test_corrupted_and_invalid_inputs(tmp_path):
    with pytest.raises(ValueError):
        baglam_bytes(b"not an image", "bozuk.png")
    with pytest.raises(ValueError):
        baglam_bytes(b"", "bos.png")
    with pytest.raises(FileNotFoundError):
        baglam_olustur(str(tmp_path / "olmayan.png"))
    unknown = tmp_path / "dosya.txt"
    unknown.write_text("merhaba", encoding="utf-8")
    with pytest.raises(ValueError):
        baglam_olustur(str(unknown))


def test_faceless_frame_degrades_gracefully():
    rng = np.random.default_rng(123)
    img = rng.integers(30, 220, (320, 320, 3), dtype=np.uint8)
    ctx = AnalysisContext(frames=[Frame(bgr=img, face_bbox=None)], fps=0.0, kaynak="yuzsuz.png")

    pad_r = PadEngine().calistir(ctx)
    assert 0.0 <= pad_r.risk_score <= 100.0
    assert np.isfinite(pad_r.risk_score)

    df_r = DeepfakeSuzgeci().calistir(ctx)
    assert 0.0 <= df_r.risk <= 100.0
    assert np.isfinite(df_r.risk)
    df_map = {c.name: c for c in df_r.pad.channels}
    assert df_map["harman_siniri"].confidence == 0.0


@pytest.mark.parametrize("boyut", [16, 32, 64, 96])
def test_low_resolution_frames_never_crash(boyut):
    rng = np.random.default_rng(boyut)
    img = rng.integers(0, 255, (boyut, boyut, 3), dtype=np.uint8)
    assert yuz_bul(img) is None if boyut < 48 else True
    bbox = (0, 0, boyut, boyut)
    ctx = AnalysisContext(frames=[Frame(bgr=img, face_bbox=bbox)], fps=0.0, kaynak="kucuk.png")

    for ad in kayitli_kanallar():
        res = kanal_olustur(ad).analyze(ctx)
        assert 0.0 <= res.attack_score <= 1.0
        assert 0.0 <= res.confidence <= 1.0
        assert np.isfinite(res.attack_score)
        assert np.isfinite(res.confidence)

    pad_r = PadEngine().calistir(ctx)
    df_r = DeepfakeSuzgeci().calistir(ctx)
    assert 0.0 <= pad_r.risk_score <= 100.0
    assert 0.0 <= df_r.risk <= 100.0


def test_single_frame_video_context_skips_video_channels():
    rng = np.random.default_rng(4)
    img = rng.integers(20, 230, (256, 256, 3), dtype=np.uint8)
    ctx = AnalysisContext(
        frames=[Frame(bgr=img, index=0, ts=0.0, face_bbox=(40, 40, 160, 160))],
        fps=25.0,
        kaynak="tek_kare.mp4",
        meta={"tur": "video"},
    )
    for ad in ("rppg", "zamansal", "zamansal_genai"):
        r = kanal_olustur(ad).analyze(ctx)
        assert r.confidence == 0.0
        assert r.error is not None

    pad_r = PadEngine().calistir(ctx)
    df_r = DeepfakeSuzgeci().calistir(ctx)
    assert np.isfinite(pad_r.risk_score)
    assert np.isfinite(df_r.risk)


def test_zero_confidence_channel_is_excluded_from_fusion():
    base = [
        ChannelResult(name="moire", attack_score=0.2, confidence=0.8),
        ChannelResult(name="doku", attack_score=0.3, confidence=0.9),
    ]
    r0, g0, _ = fusion.fuzyon(base)
    with_zero = base + [ChannelResult(name="parlama", attack_score=1.0, confidence=0.0)]
    r1, g1, _ = fusion.fuzyon(with_zero)
    assert r0 == pytest.approx(r1)
    assert g1 < g0  # toplam ağırlığa göre güven düşer

    all_zero = [ChannelResult(name="moire", attack_score=1.0, confidence=0.0)]
    rapor = fusion.rapor_olustur(all_zero, "bos.png", 1.0)
    assert rapor.risk_score == 0.0
    assert rapor.confidence == 0.0
    assert rapor.decision == KARAR_KABUL


def test_channel_exception_is_isolated():
    class PatlayanKanal(BaseChannel):
        name = "patlayan"

        def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
            raise RuntimeError("beklenmeyen hata")

    img = np.zeros((128, 128, 3), dtype=np.uint8)
    ctx = AnalysisContext(frames=[Frame(bgr=img)], fps=0.0, kaynak="test.png")
    res = PatlayanKanal().analyze(ctx)
    assert res.confidence == 0.0
    assert res.error is not None and "RuntimeError" in res.error

    motor = PadEngine(kanallar=["moire", "doku"])
    motor.kanallar.append(PatlayanKanal())
    rapor = motor.calistir(ctx)
    assert any("patlayan" in e for e in rapor.errors)
