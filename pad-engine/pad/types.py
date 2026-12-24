"""
PAD Engine — ortak veri tipleri ve çıktı sözleşmesi.

Tüm analiz kanalları bu tipleri kullanır. Tüketici orkestratörün beklediği
ortak uzman araç sözleşmesi `PadReport.to_contract()` ile üretilir.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MODEL_VERSION = "1.4.0"
TOOL_NAME = "pad-engine"

# --- karar sınıfları (belge: Gerçek/Canlı, Şüpheli, Yüksek Risk) -----------
SONUC_GERCEK = "GERCEK"
SONUC_SUPHELI = "SUPHELI"
SONUC_YUKSEK_RISK = "YUKSEK_RISK"

KARAR_KABUL = "KABUL"
KARAR_INCELE = "INSAN_INCELEMESI"
KARAR_RED = "RED"

# --- saldırı türleri (belge: PAI türleri) ----------------------------------
SALDIRI_YOK = "yok"
SALDIRI_EKRAN_REPLAY = "video_replay_ekran"
SALDIRI_BASKI = "poster_baski"
SALDIRI_MASKE = "maske"
SALDIRI_3D_KAFA = "3d_baski_kafa"
SALDIRI_DEEPFAKE = "deepfake_genai"
SALDIRI_BELIRSIZ = "belirsiz"


@dataclass
class Frame:
    """Tek bir video karesi ya da fotoğraf."""

    bgr: np.ndarray
    index: int = 0
    ts: float = 0.0
    face_bbox: tuple[int, int, int, int] | None = None  # (x, y, w, h)

    @property
    def yukseklik(self) -> int:
        return int(self.bgr.shape[0])

    @property
    def genislik(self) -> int:
        return int(self.bgr.shape[1])

    def yuz_kirp(self, pay: float = 0.0) -> np.ndarray:
        """Yüz kutusunu (isteğe bağlı payla) kırpar; kutu yoksa kareyi döndürür."""
        if self.face_bbox is None:
            return self.bgr
        x, y, w, h = self.face_bbox
        dx, dy = int(w * pay), int(h * pay)
        x0 = max(0, x - dx)
        y0 = max(0, y - dy)
        x1 = min(self.genislik, x + w + dx)
        y1 = min(self.yukseklik, y + h + dy)
        if x1 <= x0 or y1 <= y0:
            return self.bgr
        return self.bgr[y0:y1, x0:x1]


@dataclass
class AnalysisContext:
    """Kanalların ortak girdisi."""

    frames: list[Frame]
    fps: float = 0.0
    kaynak: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def primary(self) -> Frame:
        """Analizin ana karesi — yüzü bulunmuş ilk kare, yoksa ortadaki kare."""
        for f in self.frames:
            if f.face_bbox is not None:
                return f
        return self.frames[len(self.frames) // 2]

    @property
    def video_mu(self) -> bool:
        return len(self.frames) > 1

    @property
    def sure_sn(self) -> float:
        if not self.video_mu or self.fps <= 0:
            return 0.0
        return len(self.frames) / self.fps


@dataclass
class ChannelResult:
    """
    Tek bir analiz kanalının çıktısı.

    attack_score : 0..1 — 1'e yaklaştıkça saldırı lehine kanıt güçlüdür.
    confidence   : 0..1 — kanalın kendi ölçümüne ne kadar güvendiği
                   (ör. yüz bulunamadıysa, kare azsa, sinyal gürültülüyse düşer).
                   Füzyon ağırlıkları bu değerle çarpılır; 0 vermek kanalı
                   karardan tamamen çıkarır.
    """

    name: str
    attack_score: float = 0.0
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    heatmap: np.ndarray | None = None  # float32, 0..1, primary kare boyutunda
    attack_hint: str | None = None  # bu kanalın işaret ettiği PAI türü
    elapsed_ms: float = 0.0
    error: str | None = None

    def __post_init__(self) -> None:
        self.attack_score = float(np.clip(self.attack_score, 0.0, 1.0))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kanal": self.name,
            "saldiri_skoru": round(self.attack_score, 4),
            "guven": round(self.confidence, 4),
            "kanit": self.evidence,
            "olcumler": {k: _yuvarla(v) for k, v in self.metrics.items()},
            "saldiri_ipucu": self.attack_hint,
            "sure_ms": round(self.elapsed_ms, 2),
            "hata": self.error,
        }


@dataclass
class PadReport:
    """Tüm kanalların birleştirilmiş sonucu."""

    transaction_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    risk_score: float = 0.0  # 0..100
    result: str = SONUC_GERCEK
    decision: str = KARAR_KABUL
    attack_type: str = SALDIRI_YOK
    confidence: float = 0.0
    explanation: str = ""
    evidence: list[str] = field(default_factory=list)
    channels: list[ChannelResult] = field(default_factory=list)
    heatmap_path: str | None = None
    heatmap_array: np.ndarray | None = field(default=None, repr=False, compare=False)
    kaynak: str = ""
    elapsed_ms: float = 0.0
    errors: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def to_contract(self) -> dict[str, Any]:
        """
        tüketici orkestratörün beklediği ortak uzman araç sözleşmesi.

        Belgede sayılan alanlar: işlem numarası, araç/model adı, analiz sonucu,
        güven skoru, risk skoru, karar, açıklama, kanıt, model sürümü, işlem
        süresi, hata/eksik veri durumu.
        """
        return {
            "islem_no": self.transaction_id,
            "arac": TOOL_NAME,
            "model_surumu": MODEL_VERSION,
            "analiz_sonucu": self.result,
            "saldiri_turu": self.attack_type,
            "risk_skoru": round(self.risk_score, 1),
            "guven_skoru": round(self.confidence, 3),
            "karar": self.decision,
            "aciklama": self.explanation,
            "kanit": self.evidence,
            "isi_haritasi": self.heatmap_path,
            "kanallar": [c.to_dict() for c in self.channels],
            "kaynak": self.kaynak,
            "islem_suresi_ms": round(self.elapsed_ms, 2),
            "hatalar": self.errors,
            "olusturulma_zamani": self.created_at,
        }


def _yuvarla(v: Any) -> Any:
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if not np.isfinite(f):
            return None
        return round(f, 5)
    return v
