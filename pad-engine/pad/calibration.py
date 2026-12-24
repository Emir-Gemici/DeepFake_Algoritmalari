"""
Sürümlü kalibrasyon profili (thresholds.json) yükleme, doğrulama ve kaydetme.

Bu modül çekirdeğe hiçbir öğrenilmiş bileşen eklemez; yalnızca deterministik
kanal ağırlıklarını, temiz taban değerlerini ve karar eşiklerini kod
değiştirmeden dışarıdan yüklenebilir JSON profilinde saklar.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .types import MODEL_VERSION

KALIBRASYON_SEMA_SURUMU = "1.0"
GECERLI_VERI_KAYNAKLARI = ("sentetik", "gercek")


def _sonlu_float(deger: Any, ad: str) -> float:
    try:
        f = float(deger)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{ad} sayısal olmalı: {deger!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{ad} sonlu olmalı: {deger!r}")
    return f


def _varsayilan_deepfake_taban() -> dict[str, float]:
    return {
        "wavelet": 0.72,
        "residual": 0.69,
        "moire": 0.38,
        "dct_jpeg": 0.26,
        "harman_siniri": 0.24,
        "genai_spektrum": 0.08,
        "sensor_izi": 0.10,
        "zamansal_genai": 0.15,
    }


def _varsayilan_deepfake_agirlik() -> dict[str, float]:
    return {
        "harman_siniri": 1.5,
        "genai_spektrum": 1.4,
        "sensor_izi": 1.3,
        "zamansal_genai": 1.3,
        "wavelet": 1.2,
        "residual": 1.1,
        "dct_jpeg": 1.1,
        "moire": 1.0,
    }


def _varsayilan_pad_agirlik() -> dict[str, float]:
    return {
        "moire": 1.6,
        "rppg": 1.4,
        "doku": 1.3,
        "ekran_kenari": 1.2,
        "wavelet": 1.2,
        "residual": 1.1,
        "zamansal": 1.1,
        "parlama": 1.0,
        "dct_jpeg": 1.0,
        "keskinlik": 0.9,
        "sikistirma": 0.6,
    }


@dataclass
class DeepfakeCalibration:
    clean_baseline: dict[str, float] = field(default_factory=_varsayilan_deepfake_taban)
    default_baseline: float = 0.20
    weights: dict[str, float] = field(default_factory=_varsayilan_deepfake_agirlik)
    threshold_suspicious: float = 22.0
    threshold_high_risk: float = 55.0
    min_reject_confidence: float = 0.40
    layer_trigger_threshold: float = 0.50
    moire_dominance_threshold: float = 0.55
    moire_min_confidence: float = 0.40

    def validate(self) -> None:
        self.default_baseline = _sonlu_float(self.default_baseline, "deepfake.default_baseline")
        if not (0.0 <= self.default_baseline <= 0.95):
            raise ValueError(
                f"deepfake.default_baseline [0.0, 0.95] aralığında olmalı: {self.default_baseline}"
            )
        for k, v in self.clean_baseline.items():
            f = _sonlu_float(v, f"deepfake.clean_baseline.{k}")
            if not (0.0 <= f <= 0.95):
                raise ValueError(f"deepfake.clean_baseline.{k} [0.0, 0.95] aralığında olmalı: {f}")
            self.clean_baseline[k] = f
        for k, v in self.weights.items():
            f = _sonlu_float(v, f"deepfake.weights.{k}")
            if f < 0.0:
                raise ValueError(f"deepfake.weights.{k} negatif olamaz: {f}")
            self.weights[k] = f
        self.threshold_suspicious = _sonlu_float(
            self.threshold_suspicious, "deepfake.threshold_suspicious"
        )
        self.threshold_high_risk = _sonlu_float(
            self.threshold_high_risk, "deepfake.threshold_high_risk"
        )
        if not (0.0 < self.threshold_suspicious < self.threshold_high_risk <= 100.0):
            raise ValueError(
                "deepfake eşikleri 0 < threshold_suspicious < threshold_high_risk <= 100 olmalı"
            )
        self.min_reject_confidence = _sonlu_float(
            self.min_reject_confidence, "deepfake.min_reject_confidence"
        )
        if not (0.0 <= self.min_reject_confidence <= 1.0):
            raise ValueError("deepfake.min_reject_confidence [0, 1] aralığında olmalı")
        self.layer_trigger_threshold = _sonlu_float(
            self.layer_trigger_threshold, "deepfake.layer_trigger_threshold"
        )
        if not (0.0 <= self.layer_trigger_threshold <= 1.0):
            raise ValueError("deepfake.layer_trigger_threshold [0, 1] aralığında olmalı")
        self.moire_dominance_threshold = _sonlu_float(
            self.moire_dominance_threshold, "deepfake.moire_dominance_threshold"
        )
        if not (0.0 <= self.moire_dominance_threshold <= 1.0):
            raise ValueError("deepfake.moire_dominance_threshold [0, 1] aralığında olmalı")
        self.moire_min_confidence = _sonlu_float(
            self.moire_min_confidence, "deepfake.moire_min_confidence"
        )
        if not (0.0 <= self.moire_min_confidence <= 1.0):
            raise ValueError("deepfake.moire_min_confidence [0, 1] aralığında olmalı")

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean_baseline": {k: round(float(v), 5) for k, v in self.clean_baseline.items()},
            "default_baseline": round(float(self.default_baseline), 5),
            "weights": {k: round(float(v), 5) for k, v in self.weights.items()},
            "threshold_suspicious": round(float(self.threshold_suspicious), 3),
            "threshold_high_risk": round(float(self.threshold_high_risk), 3),
            "min_reject_confidence": round(float(self.min_reject_confidence), 4),
            "layer_trigger_threshold": round(float(self.layer_trigger_threshold), 4),
            "moire_dominance_threshold": round(float(self.moire_dominance_threshold), 4),
            "moire_min_confidence": round(float(self.moire_min_confidence), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeepfakeCalibration:
        base = cls()
        return cls(
            clean_baseline=dict(data.get("clean_baseline", base.clean_baseline)),
            default_baseline=data.get("default_baseline", base.default_baseline),
            weights=dict(data.get("weights", base.weights)),
            threshold_suspicious=data.get("threshold_suspicious", base.threshold_suspicious),
            threshold_high_risk=data.get("threshold_high_risk", base.threshold_high_risk),
            min_reject_confidence=data.get("min_reject_confidence", base.min_reject_confidence),
            layer_trigger_threshold=data.get(
                "layer_trigger_threshold", base.layer_trigger_threshold
            ),
            moire_dominance_threshold=data.get(
                "moire_dominance_threshold", base.moire_dominance_threshold
            ),
            moire_min_confidence=data.get("moire_min_confidence", base.moire_min_confidence),
        )


@dataclass
class PadCalibration:
    weights: dict[str, float] = field(default_factory=_varsayilan_pad_agirlik)
    threshold_suspicious: float = 35.0
    threshold_high_risk: float = 70.0
    min_reject_confidence: float = 0.35

    def validate(self) -> None:
        for k, v in self.weights.items():
            f = _sonlu_float(v, f"pad.weights.{k}")
            if f < 0.0:
                raise ValueError(f"pad.weights.{k} negatif olamaz: {f}")
            self.weights[k] = f
        self.threshold_suspicious = _sonlu_float(
            self.threshold_suspicious, "pad.threshold_suspicious"
        )
        self.threshold_high_risk = _sonlu_float(self.threshold_high_risk, "pad.threshold_high_risk")
        if not (0.0 < self.threshold_suspicious < self.threshold_high_risk <= 100.0):
            raise ValueError(
                "pad eşikleri 0 < threshold_suspicious < threshold_high_risk <= 100 olmalı"
            )
        self.min_reject_confidence = _sonlu_float(
            self.min_reject_confidence, "pad.min_reject_confidence"
        )
        if not (0.0 <= self.min_reject_confidence <= 1.0):
            raise ValueError("pad.min_reject_confidence [0, 1] aralığında olmalı")

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": {k: round(float(v), 5) for k, v in self.weights.items()},
            "threshold_suspicious": round(float(self.threshold_suspicious), 3),
            "threshold_high_risk": round(float(self.threshold_high_risk), 3),
            "min_reject_confidence": round(float(self.min_reject_confidence), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PadCalibration:
        base = cls()
        return cls(
            weights=dict(data.get("weights", base.weights)),
            threshold_suspicious=data.get("threshold_suspicious", base.threshold_suspicious),
            threshold_high_risk=data.get("threshold_high_risk", base.threshold_high_risk),
            min_reject_confidence=data.get("min_reject_confidence", base.min_reject_confidence),
        )


@dataclass
class CalibrationProfile:
    schema_version: str = KALIBRASYON_SEMA_SURUMU
    model_version: str = MODEL_VERSION
    profile_name: str = "varsayilan"
    data_source: str = "sentetik"
    dataset_name: str = "sentetik_varsayilan"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    sample_counts: dict[str, int] = field(default_factory=lambda: {"gercek": 0, "sahte": 0})
    notes: str = (
        "Sentetik veriden türetilmiş varsayılan profil. Saha doğruluğu değildir; "
        "gerçek veri kümesiyle yeniden kalibre edilmelidir."
    )
    deepfake: DeepfakeCalibration = field(default_factory=DeepfakeCalibration)
    pad: PadCalibration = field(default_factory=PadCalibration)

    def validate(self) -> CalibrationProfile:
        if str(self.schema_version) != KALIBRASYON_SEMA_SURUMU:
            raise ValueError(
                f"Desteklenmeyen kalibrasyon şema sürümü: {self.schema_version!r} "
                f"(beklenen: {KALIBRASYON_SEMA_SURUMU!r})"
            )
        if self.data_source not in GECERLI_VERI_KAYNAKLARI:
            raise ValueError(
                f"data_source {GECERLI_VERI_KAYNAKLARI} değerlerinden biri olmalı: "
                f"{self.data_source!r}"
            )
        self.deepfake.validate()
        self.pad.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "model_version": self.model_version,
            "profile_name": self.profile_name,
            "data_source": self.data_source,
            "dataset_name": self.dataset_name,
            "created_at": self.created_at,
            "sample_counts": dict(self.sample_counts),
            "notes": self.notes,
            "deepfake": self.deepfake.to_dict(),
            "pad": self.pad.to_dict(),
        }

    @classmethod
    def default(cls) -> CalibrationProfile:
        return cls().validate()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationProfile:
        if not isinstance(data, dict):
            raise ValueError("Kalibrasyon profili JSON nesnesi olmalıdır")
        profil = cls(
            schema_version=str(data.get("schema_version", "")),
            model_version=str(data.get("model_version", MODEL_VERSION)),
            profile_name=str(data.get("profile_name", "ozel")),
            data_source=str(data.get("data_source", "")),
            dataset_name=str(data.get("dataset_name", "")),
            created_at=str(
                data.get("created_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
            ),
            sample_counts={str(k): int(v) for k, v in dict(data.get("sample_counts", {})).items()},
            notes=str(data.get("notes", "")),
            deepfake=DeepfakeCalibration.from_dict(dict(data.get("deepfake", {}))),
            pad=PadCalibration.from_dict(dict(data.get("pad", {}))),
        )
        return profil.validate()


def kalibrasyon_yukle(yol: str | os.PathLike[str]) -> CalibrationProfile:
    """Sürümlü thresholds.json dosyasını okur ve doğrular."""
    p = Path(yol)
    with p.open("r", encoding="utf-8") as f:
        veri = json.load(f)
    return CalibrationProfile.from_dict(veri)


def kalibrasyon_kaydet(profil: CalibrationProfile, yol: str | os.PathLike[str]) -> Path:
    """Doğrulanmış kalibrasyon profilini JSON olarak kaydeder."""
    p = Path(yol)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(profil.to_dict(), f, ensure_ascii=False, indent=2)
    return p
