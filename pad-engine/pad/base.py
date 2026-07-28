"""Analiz kanalı temel sınıfı ve kanal kayıt defteri."""

from __future__ import annotations

import time
import traceback
from typing import Callable

from .types import AnalysisContext, ChannelResult


class BaseChannel:
    """
    Tek bir PAD analiz kanalı.

    Alt sınıflar yalnızca `_analyze` yazar; süre ölçümü, hata yakalama ve
    boş sonuç üretimi burada hallolur. Bir kanal asla istisna fırlatmamalıdır:
    hata durumunda confidence=0 ile sonuç döner, füzyon o kanalı yok sayar.
    """

    name: str = "temel"
    requires_video: bool = False
    default_weight: float = 1.0
    aciklama: str = ""

    def analyze(self, ctx: AnalysisContext) -> ChannelResult:
        t0 = time.perf_counter()
        if self.requires_video and not ctx.video_mu:
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                error="video gerekiyor, tek kare verildi",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        try:
            sonuc = self._analyze(ctx)
        except Exception as exc:  # kanal hatası tüm analizi düşürmemeli
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                error=f"{type(exc).__name__}: {exc}",
                metrics={"traceback_satiri": len(traceback.format_exc().splitlines())},
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        sonuc.name = self.name
        sonuc.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return sonuc

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:  # pragma: no cover
        raise NotImplementedError


# --- kayıt defteri ---------------------------------------------------------
_KAYIT: dict[str, Callable[[], BaseChannel]] = {}


def kanal_kaydet(fabrika: Callable[[], BaseChannel]) -> Callable[[], BaseChannel]:
    """Kanal sınıfını kayıt defterine ekleyen dekoratör."""
    ornek = fabrika()
    _KAYIT[ornek.name] = fabrika
    return fabrika


def kanal_olustur(ad: str) -> BaseChannel:
    return _KAYIT[ad]()


def kayitli_kanallar() -> list[str]:
    return sorted(_KAYIT)
