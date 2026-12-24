"""
Opsiyonel harici doğrulayıcı (hibrit arayüz) sözleşmesi.

Çekirdek analiz kanalları %100 modelsiz, deterministik ve açıklanabilir kalır.
Bu modül hiçbir ML/DL bağımlılığı getirmez; yalnızca modelsiz ön-filtre
sonrasında şüpheli/insan-incelemesi gerektiren vakaları dışarıdan bağlanabilir
opsiyonel bir doğrulayıcıya (ör. kurum içi model servisi, insan inceleme kuyruğu,
özel eklenti) yönlendirmek için temiz bir Protocol ve orkestrasyon sarmalayıcısı
tanımlar.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .deepfake import DeepfakeRaporu, DeepfakeSuzgeci
from .engine import PadEngine
from .types import (
    KARAR_INCELE,
    KARAR_KABUL,
    KARAR_RED,
    SONUC_GERCEK,
    SONUC_YUKSEK_RISK,
    AnalysisContext,
    PadReport,
)


@dataclass
class VerifierResult:
    """Harici doğrulayıcının standart çıktı sözleşmesi."""

    verifier_name: str
    verdict: str  # SONUC_GERCEK | SONUC_SUPHELI | SONUC_YUKSEK_RISK | özel etiket
    score: float  # 0..1 (1 = sahte/saldırı lehine)
    confidence: float  # 0..1
    model_based: bool = True
    evidence: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    error: str | None = None

    def __post_init__(self) -> None:
        self.score = float(np.clip(self.score, 0.0, 1.0))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dogrulayici": self.verifier_name,
            "sonuc": self.verdict,
            "skor": round(self.score, 4),
            "guven": round(self.confidence, 4),
            "model_tabanli": bool(self.model_based),
            "kanit": list(self.evidence),
            "ek_bilgi": dict(self.metadata),
            "sure_ms": round(self.elapsed_ms, 2),
            "hata": self.error,
        }


@runtime_checkable
class ExternalVerifier(Protocol):
    """Şüpheli vakalar için dışarıdan bağlanabilir opsiyonel doğrulayıcı protokolü."""

    name: str

    def verify(self, ctx: AnalysisContext, report: PadReport) -> VerifierResult: ...


@dataclass
class EscalationPolicy:
    """
    Harici doğrulayıcının ne zaman çağrılacağını belirleyen kural.

    Varsayılan: yalnızca çekirdek `INSAN_INCELEMESI` döndürdüğünde tetiklenir.
    Böylece temiz (`KABUL`) ve bariz vakalarda ekstra maliyet oluşmaz.
    """

    trigger_decisions: tuple[str, ...] = (KARAR_INCELE,)
    min_risk: float | None = None
    max_risk: float | None = None
    always: bool = False

    def should_escalate(self, report: PadReport) -> bool:
        if self.always:
            return True
        if self.trigger_decisions and report.decision in self.trigger_decisions:
            return True
        if self.min_risk is not None and report.risk_score >= self.min_risk:
            if self.max_risk is None or report.risk_score <= self.max_risk:
                return True
        return False


def _nihai_karar_birlestir(
    core_report: PadReport,
    verifier_result: VerifierResult | None,
    min_verifier_confidence: float = 0.70,
) -> str:
    """
    Muhafazakâr karar birleştirme kuralı.

    Harici doğrulayıcı yoksa, hata verdiyse veya güveni eşiğin altındaysa
    çekirdeğin kararı aynen korunur.
    """
    if (
        verifier_result is None
        or verifier_result.error is not None
        or verifier_result.confidence < min_verifier_confidence
    ):
        return core_report.decision
    if verifier_result.verdict == SONUC_YUKSEK_RISK:
        return KARAR_RED
    if verifier_result.verdict == SONUC_GERCEK and core_report.decision == KARAR_INCELE:
        return KARAR_KABUL
    return core_report.decision


@dataclass
class HybridReport:
    """Çekirdek raporu + opsiyonel harici doğrulayıcı çıktısı."""

    core: PadReport | DeepfakeRaporu
    escalated: bool
    verifier_result: VerifierResult | None = None
    final_decision: str = KARAR_INCELE

    @property
    def pad_report(self) -> PadReport:
        return self.core.pad if isinstance(self.core, DeepfakeRaporu) else self.core

    def to_contract(self) -> dict[str, Any]:
        """
        Çekirdek sözleşmenin tüm alanlarını değiştirmeden korur ve
        `harici_dogrulayici` anahtarını ekler.
        """
        sozlesme = self.core.to_contract()
        sozlesme["harici_dogrulayici"] = {
            "tetiklendi": bool(self.escalated),
            "cekirdek_modelsiz": True,
            "nihai_karar": self.final_decision,
            "sonuc": self.verifier_result.to_dict() if self.verifier_result is not None else None,
        }
        return sozlesme


class HybridPipeline:
    """
    Modelsiz çekirdeği önce çalıştırıp yalnızca politika gerektirirse
    harici doğrulayıcıyı çağıran güvenli sarmalayıcı.
    """

    def __init__(
        self,
        core: PadEngine | DeepfakeSuzgeci,
        verifier: ExternalVerifier | None = None,
        policy: EscalationPolicy | None = None,
        min_verifier_confidence: float = 0.70,
    ) -> None:
        self.core = core
        self.verifier = verifier
        self.policy = policy or EscalationPolicy()
        self.min_verifier_confidence = float(np.clip(min_verifier_confidence, 0.0, 1.0))

    def calistir(
        self,
        ctx: AnalysisContext,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
    ) -> HybridReport:
        core_rapor = self.core.calistir(
            ctx, isi_haritasi_yolu=isi_haritasi_yolu, pano_yolu=pano_yolu
        )
        pad_r = core_rapor.pad if isinstance(core_rapor, DeepfakeRaporu) else core_rapor

        if self.verifier is None or not self.policy.should_escalate(pad_r):
            return HybridReport(
                core=core_rapor,
                escalated=False,
                verifier_result=None,
                final_decision=pad_r.decision,
            )

        t0 = time.perf_counter()
        try:
            v_res = self.verifier.verify(ctx, pad_r)
            if v_res.elapsed_ms <= 0.0:
                v_res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:  # harici doğrulayıcı hatası çekirdek kararı bozmaz
            v_res = VerifierResult(
                verifier_name=getattr(self.verifier, "name", type(self.verifier).__name__),
                verdict=pad_r.result,
                score=0.0,
                confidence=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )

        nihai = _nihai_karar_birlestir(
            pad_r, v_res, min_verifier_confidence=self.min_verifier_confidence
        )
        return HybridReport(
            core=core_rapor,
            escalated=True,
            verifier_result=v_res,
            final_decision=nihai,
        )

    def dosya(
        self,
        yol: str,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
        max_kare: int = 60,
        atlama: int = 1,
    ) -> HybridReport:
        from .io_utils import baglam_olustur

        ctx = baglam_olustur(yol, max_kare=max_kare, atlama=atlama)
        return self.calistir(ctx, isi_haritasi_yolu=isi_haritasi_yolu, pano_yolu=pano_yolu)
