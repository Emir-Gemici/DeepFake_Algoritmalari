"""Kanal kayıt, ayrım, determinizm ve video kanalları testleri."""

from __future__ import annotations

import cv2
import numpy as np

import pad.channels  # noqa: F401
from pad.base import kanal_olustur, kayitli_kanallar
from pad.channels import DEEPFAKE_SIRA, VARSAYILAN_SIRA
from pad.channels.dct_jpeg import DctJpegChannel
from pad.channels.residual import ResidualChannel
from pad.channels.wavelet import WaveletChannel
from pad.deepfake import DeepfakeSuzgeci
from pad.engine import PadEngine
from pad.types import AnalysisContext, Frame


def _ctx(img: np.ndarray, kaynak: str = "ornek.jpg") -> AnalysisContext:
    h, w = img.shape[:2]
    b = (w // 2 - 130, h // 2 - 160, 260, 320)
    return AnalysisContext(frames=[Frame(bgr=img, face_bbox=b)], fps=0.0, kaynak=kaynak)


def _jpeg(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def test_channel_registry_and_workloads():
    tum = kayitli_kanallar()
    assert len(tum) == 15
    assert len(VARSAYILAN_SIRA) == 11
    assert len(DEEPFAKE_SIRA) == 8
    assert set(VARSAYILAN_SIRA).issubset(tum)
    assert set(DEEPFAKE_SIRA).issubset(tum)


def test_pad_replay_scores_higher_than_real(pad_real_ctx, pad_replay_ctx):
    motor = PadEngine()
    rg = motor.calistir(pad_real_ctx)
    rs = motor.calistir(pad_replay_ctx)
    assert rs.risk_score > rg.risk_score
    by_name_g = {c.name: c for c in rg.channels}
    by_name_s = {c.name: c for c in rs.channels}
    for uzman in ("moire", "ekran_kenari", "parlama"):
        assert by_name_s[uzman].error is None
        assert by_name_s[uzman].attack_score > by_name_g[uzman].attack_score


def test_forensic_dct_jpeg(forensic_base_image):
    k = DctJpegChannel()
    tek = k.analyze(_ctx(_jpeg(forensic_base_image, 95)))
    cift = k.analyze(_ctx(_jpeg(_jpeg(forensic_base_image, 90), 40)))
    yama_img = _jpeg(forensic_base_image, 92).copy()
    yama_img[150:330, 150:330] = _jpeg(yama_img[150:330, 150:330], 18)
    yama = k.analyze(_ctx(yama_img))

    assert tek.error is None and cift.error is None and yama.error is None
    assert cift.metrics["double_jpeg_skoru"] > tek.metrics["double_jpeg_skoru"]
    assert yama.attack_score > tek.attack_score


def test_forensic_wavelet(forensic_base_image):
    k = WaveletChannel()
    dok = k.analyze(_ctx(forensic_base_image))
    yum = k.analyze(_ctx(cv2.GaussianBlur(forensic_base_image, (0, 0), 2.2)))

    assert dok.error is None and yum.error is None
    assert yum.attack_score > dok.attack_score
    assert dok.heatmap is not None and dok.heatmap.shape == forensic_base_image.shape[:2]


def test_forensic_residual_and_gaussian_kurtosis(forensic_base_image):
    k = ResidualChannel()
    dok = k.analyze(_ctx(forensic_base_image))
    yum = k.analyze(_ctx(cv2.GaussianBlur(forensic_base_image, (0, 0), 2.2)))
    xx = np.arange(forensic_base_image.shape[1])
    g = (0.86 + 0.14 * np.sin(2 * np.pi * xx / 4.0))[None, :, None]
    izg = k.analyze(_ctx(np.clip(forensic_base_image.astype(np.float32) * g, 0, 255).astype(np.uint8)))

    assert yum.attack_score > dok.attack_score
    assert izg.attack_score > dok.attack_score

    rng = np.random.default_rng(0)
    gur = np.clip(128 + rng.normal(0, 12, (512, 512, 3)), 0, 255).astype(np.uint8)
    rg = k.analyze(_ctx(gur))
    assert 2.7 <= rg.metrics["residual_kurtosis"] <= 3.3


def test_deepfake_channels_and_filter(camera_clean_ctx, face_swap_ctx, upscaled_2x_ctx):
    suzgec = DeepfakeSuzgeci()
    r_clean = suzgec.calistir(camera_clean_ctx)
    r_swap = suzgec.calistir(face_swap_ctx)
    r_up = suzgec.calistir(upscaled_2x_ctx)

    assert len(r_clean.katmanlar) == 5
    assert r_swap.risk > r_clean.risk
    assert r_up.risk > r_clean.risk

    swap_map = {c.name: c for c in r_swap.pad.channels}
    up_map = {c.name: c for c in r_up.pad.channels}
    clean_map = {c.name: c for c in r_clean.pad.channels}
    assert swap_map["harman_siniri"].attack_score > clean_map["harman_siniri"].attack_score
    assert up_map["genai_spektrum"].attack_score > clean_map["genai_spektrum"].attack_score


def test_cfa_absence_is_never_scored_as_evidence(forensic_base_image):
    cfa = kanal_olustur("sensor_izi")
    res = cfa.analyze(_ctx(forensic_base_image))
    assert res.error is None
    assert res.confidence == 0.0


def test_video_pad_channels(live_rppg_video_ctx, planar_replay_video_ctx):
    rppg = kanal_olustur("rppg")
    rc = rppg.analyze(live_rppg_video_ctx)
    rr = rppg.analyze(planar_replay_video_ctx)
    assert rc.error is None and rr.error is None
    assert rc.attack_score < 0.25
    assert rr.attack_score > 0.6

    zam = kanal_olustur("zamansal")
    zc = zam.analyze(live_rppg_video_ctx)
    zr = zam.analyze(planar_replay_video_ctx)
    assert zc.error is None and zr.error is None
    assert zr.attack_score > zc.attack_score


def test_temporal_genai_video_separation(real_deepfake_video_ctx, fake_deepfake_video_ctx):
    ch = kanal_olustur("zamansal_genai")
    rr = ch.analyze(real_deepfake_video_ctx)
    rf = ch.analyze(fake_deepfake_video_ctx)
    assert rr.error is None and rf.error is None
    assert rf.attack_score > rr.attack_score


def test_engines_are_deterministic(pad_replay_ctx, face_swap_ctx):
    m = PadEngine()
    p1 = m.calistir(pad_replay_ctx)
    p2 = m.calistir(pad_replay_ctx)
    assert p1.risk_score == p2.risk_score
    assert p1.decision == p2.decision
    assert [(c.name, c.attack_score, c.confidence) for c in p1.channels] == [
        (c.name, c.attack_score, c.confidence) for c in p2.channels
    ]

    s = DeepfakeSuzgeci()
    d1 = s.calistir(face_swap_ctx)
    d2 = s.calistir(face_swap_ctx)
    assert d1.risk == d2.risk
    assert d1.karar == d2.karar
    assert [(k.ad, k.skor, k.guven) for k in d1.katmanlar] == [
        (k.ad, k.skor, k.guven) for k in d2.katmanlar
    ]
