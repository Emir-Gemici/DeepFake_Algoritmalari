"""pad_mini_katkisi PreControl uyumluluk testi (7 test, izole CI uyumlu)."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PAD_MINI_CONTRIB = REPO_ROOT / "pad_mini_katkisi"


def _build_pad_mini_stubs() -> dict[str, types.ModuleType]:
    """GitHub Actions gibi kardeş `pad_mini` deposu olmayan ortamlar için sözleşme stub'ları."""
    config_mod = types.ModuleType("config")
    config_mod.EXPERIMENTAL_CFA_BLOCK_SIZE = 32
    config_mod.EXPERIMENTAL_CFA_MINIMUM_SIDE = 96
    config_mod.EXPERIMENTAL_CFA_MAXIMUM_SIDE = 640
    config_mod.EXPERIMENTAL_CFA_MINIMUM_BLOCKS = 9
    config_mod.EXPERIMENTAL_CFA_MINIMUM_BLOCK_ENERGY = 0.35
    config_mod.EXPERIMENTAL_CFA_MINIMUM_BLOCK_COVERAGE = 0.85
    config_mod.EXPERIMENTAL_CFA_UNSUPPORTED_CLIPPING = 0.35
    config_mod.EXPERIMENTAL_CFA_BACKGROUND_TRACE_GATE = 0.20
    config_mod.EXPERIMENTAL_CFA_MISMATCH_START = 0.30
    config_mod.EXPERIMENTAL_CFA_MISMATCH_FULL = 0.70
    config_mod.EXPERIMENTAL_CFA_TRIGGER_SCORE = 55.0
    config_mod.EXPERIMENTAL_CFA_SUPPORTING_SCORE = 30.0
    config_mod.EXPERIMENTAL_CFA_TARGET_BLOCK_COUNT = 24
    config_mod.EXPERIMENTAL_CFA_MAXIMUM_RELIABILITY = 0.55
    config_mod.EXPERIMENTAL_CFA_HISTORY_SIZE = 10
    config_mod.EXPERIMENTAL_CFA_INVALID_RESET_FRAMES = 4

    data_models_mod = types.ModuleType("data_models")

    class FaceBox:
        def __init__(self, x: int, y: int, width: int, height: int):
            self.x = x
            self.y = y
            self.width = width
            self.height = height

        def clamp_to_frame(self, frame_width: int, frame_height: int) -> FaceBox:
            left = max(0, self.x)
            top = max(0, self.y)
            right = min(frame_width, self.x + self.width)
            bottom = min(frame_height, self.y + self.height)
            return FaceBox(left, top, max(0, right - left), max(0, bottom - top))

    data_models_mod.FaceBox = FaceBox

    norm_mod = types.ModuleType("deterministic_normalization")

    def smoothstep(value: float, start: float, full: float) -> float:
        start_f, full_f = float(start), float(full)
        if full_f <= start_f:
            raise ValueError("smoothstep requires full > start")
        t = float(np.clip((float(value) - start_f) / (full_f - start_f), 0.0, 1.0))
        return t * t * (3.0 - 2.0 * t)

    norm_mod.smoothstep = smoothstep

    mfa_mod = types.ModuleType("model_free_analysis")

    @dataclass
    class ModelFreeROI:
        name: str
        image: np.ndarray | None
        frame_box: tuple[int, int, int, int] | None
        mask: np.ndarray | None = None
        coordinate_space: str = "raw_frame"
        transform_history: list[str] = field(default_factory=list)
        semantic_basis: str = "guide_relative"
        valid: bool = True
        reason: str | None = None

    @dataclass
    class ModelFreeAnalysisResult:
        module_name: str
        available: bool
        raw_features: dict[str, Any] = field(default_factory=dict)
        raw_score: float | None = None
        stabilized_score: float | None = None
        confidence: float | None = 0.0
        status: str = "Unavailable"
        evidence: list[str] = field(default_factory=list)
        warnings: list[str] = field(default_factory=list)
        debug_data: dict[str, Any] = field(default_factory=dict)
        calibrated: bool = False
        evidence_family: str = "unassigned"
        attack_targets: list[str] = field(default_factory=list)
        reason_codes: list[str] = field(default_factory=list)
        human_explanation: str = ""
        visualization_paths: dict[str, str] = field(default_factory=dict)
        runtime_ms: float = 0.0
        triggered: bool = False

        @property
        def score(self) -> float | None:
            if not self.available:
                return None
            return self.stabilized_score if self.stabilized_score is not None else self.raw_score

        @property
        def supported(self) -> bool:
            return bool(self.available)

        @property
        def reliability(self) -> float:
            return float(np.clip(float(self.confidence or 0.0), 0.0, 1.0))

        @classmethod
        def unavailable(cls, module_name, reason, debug_data=None, calibrated=False):
            details = dict(debug_data or {})
            details.setdefault("quality_status", reason)
            return cls(
                module_name=module_name,
                available=False,
                raw_score=None,
                stabilized_score=None,
                confidence=0.0,
                status="Unavailable",
                evidence=[reason],
                debug_data=details,
                calibrated=calibrated,
            )

    @dataclass
    class ModelFreePreControlContext:
        face_quality_valid: bool
        quality_reason: str | None
        rois: dict[str, ModelFreeROI]

    class ModelFreePreControlContextBuilder:
        def build(self, frame_timestamp, original_frame, analysis_frame, face_box):
            fh, fw = analysis_frame.shape[:2]
            sb = face_box.clamp_to_frame(fw, fh)
            raw_face = analysis_frame[sb.y : sb.y + sb.height, sb.x : sb.x + sb.width]
            bg_mask = np.ones((fh, fw), dtype=np.uint8)
            bg_mask[sb.y : sb.y + sb.height, sb.x : sb.x + sb.width] = 0
            return ModelFreePreControlContext(
                face_quality_valid=True,
                quality_reason=None,
                rois={
                    "raw_face": ModelFreeROI(
                        name="raw_face",
                        image=raw_face,
                        frame_box=(sb.x, sb.y, sb.width, sb.height),
                        coordinate_space="raw_frame",
                        transform_history=["decoded_bgr"],
                    ),
                    "background_ring": ModelFreeROI(
                        name="background_ring",
                        image=analysis_frame,
                        frame_box=(0, 0, fw, fh),
                        mask=bg_mask,
                        coordinate_space="raw_frame",
                        transform_history=["decoded_bgr"],
                    ),
                },
            )

    mfa_mod.ModelFreeROI = ModelFreeROI
    mfa_mod.ModelFreeAnalysisResult = ModelFreeAnalysisResult
    mfa_mod.ModelFreePreControlContext = ModelFreePreControlContext
    mfa_mod.ModelFreePreControlContextBuilder = ModelFreePreControlContextBuilder

    return {
        "config": config_mod,
        "data_models": data_models_mod,
        "deterministic_normalization": norm_mod,
        "model_free_analysis": mfa_mod,
    }


def test_pad_mini_cfa_pre_control_suite(monkeypatch):
    test_file = PAD_MINI_CONTRIB / "tests" / "test_cfa_pre_control.py"
    assert test_file.exists(), f"missing {test_file}"

    monkeypatch.syspath_prepend(str(PAD_MINI_CONTRIB))
    # Eğer ortamda gerçek pad_mini yoksa sözleşme stub'larını yalnızca bu test için enjekte et.
    if "config" not in sys.modules:
        for name, mod in _build_pad_mini_stubs().items():
            monkeypatch.setitem(sys.modules, name, mod)

    # Önceki bir modül önbelleği varsa temizle ki doğru stub/modülle yüklensin.
    monkeypatch.delitem(sys.modules, "cfa_pre_control", raising=False)

    spec = importlib.util.spec_from_file_location("test_cfa_pre_control_loaded", test_file)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)

    suite = unittest.defaultTestLoader.loadTestsFromModule(loaded)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.testsRun == 7
    assert result.wasSuccessful()
