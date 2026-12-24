"""Opsiyonel harici doğrulayıcı arayüzü ve çekirdek modelsizlik (saflık) testleri."""

from __future__ import annotations

import sys

from pad.calibration import CalibrationProfile
from pad.deepfake import DeepfakeSuzgeci
from pad.engine import PadEngine
from pad.types import (
    KARAR_INCELE,
    KARAR_KABUL,
    KARAR_RED,
    SONUC_YUKSEK_RISK,
    AnalysisContext,
    PadReport,
)
from pad.verifier import (
    EscalationPolicy,
    ExternalVerifier,
    HybridPipeline,
    VerifierResult,
)


class MockVerifier:
    name = "mock-verifier"

    def __init__(self, verdict: str = SONUC_YUKSEK_RISK, confidence: float = 0.9, fail: bool = False):
        self.verdict = verdict
        self.confidence = confidence
        self.fail = fail
        self.calls = 0

    def verify(self, ctx: AnalysisContext, report: PadReport) -> VerifierResult:
        self.calls += 1
        if self.fail:
            raise RuntimeError("harici servis kapalı")
        return VerifierResult(
            verifier_name=self.name,
            verdict=self.verdict,
            score=0.92,
            confidence=self.confidence,
            evidence=["mock doğrulayıcı yüksek risk bildirdi"],
        )


def test_clean_case_skips_external_verifier(camera_clean_ctx):
    profil = CalibrationProfile.default()
    profil.deepfake.threshold_suspicious = 90.0
    profil.deepfake.threshold_high_risk = 95.0
    verifier = MockVerifier()
    assert isinstance(verifier, ExternalVerifier)

    pipe = HybridPipeline(DeepfakeSuzgeci(profil=profil), verifier=verifier)
    rapor = pipe.calistir(camera_clean_ctx)
    assert rapor.escalated is False
    assert verifier.calls == 0
    assert rapor.final_decision == KARAR_KABUL

    sozlesme = rapor.to_contract()
    assert sozlesme["harici_dogrulayici"]["tetiklendi"] is False
    assert sozlesme["harici_dogrulayici"]["cekirdek_modelsiz"] is True
    assert sozlesme["suzgec"]["model_kullanildi"] is False


def test_suspicious_case_triggers_verifier_and_preserves_contract(face_swap_ctx, pad_replay_ctx):
    # Deepfake modu
    df_profil = CalibrationProfile.default()
    df_profil.deepfake.threshold_suspicious = 1.0
    df_profil.deepfake.threshold_high_risk = 99.0
    verifier = MockVerifier(verdict=SONUC_YUKSEK_RISK, confidence=0.9)
    pipe_df = HybridPipeline(
        DeepfakeSuzgeci(profil=df_profil),
        verifier=verifier,
        policy=EscalationPolicy(trigger_decisions=(KARAR_INCELE,)),
    )
    hr = pipe_df.calistir(face_swap_ctx)
    assert hr.escalated is True
    assert verifier.calls == 1
    assert hr.final_decision == KARAR_RED
    contract = hr.to_contract()
    assert "suzgec" in contract and "harici_dogrulayici" in contract
    assert contract["harici_dogrulayici"]["sonuc"]["dogrulayici"] == "mock-verifier"

    # PAD modu
    pad_profil = CalibrationProfile.default()
    pad_profil.pad.threshold_suspicious = 1.0
    pad_profil.pad.threshold_high_risk = 99.0
    v_pad = MockVerifier(verdict=SONUC_YUKSEK_RISK, confidence=0.9)
    pipe_pad = HybridPipeline(PadEngine(profil=pad_profil), verifier=v_pad)
    hr_pad = pipe_pad.calistir(pad_replay_ctx)
    assert hr_pad.escalated is True
    assert v_pad.calls == 1
    assert hr_pad.to_contract()["harici_dogrulayici"]["cekirdek_modelsiz"] is True


def test_failing_verifier_preserves_core_decision(face_swap_ctx):
    df_profil = CalibrationProfile.default()
    df_profil.deepfake.threshold_suspicious = 1.0
    df_profil.deepfake.threshold_high_risk = 99.0
    failing = MockVerifier(fail=True)
    pipe = HybridPipeline(DeepfakeSuzgeci(profil=df_profil), verifier=failing)
    hr = pipe.calistir(face_swap_ctx)
    assert hr.escalated is True
    assert hr.verifier_result is not None
    assert hr.verifier_result.error is not None and "RuntimeError" in hr.verifier_result.error
    assert hr.final_decision == hr.pad_report.decision


def test_core_has_zero_ml_framework_imports():
    yasak = {"torch", "tensorflow", "onnxruntime", "timm", "transformers", "keras"}
    yuklu = yasak.intersection(sys.modules.keys())
    assert not yuklu, f"Çekirdekte beklenmeyen ML bağımlılığı: {sorted(yuklu)}"
