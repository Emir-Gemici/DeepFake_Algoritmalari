"""
Tek geçişte birleşik analiz motoru (PAD + 5 Katmanlı Deepfake).

`PadEngine` (11 kanal) ve `DeepfakeSuzgeci` (8 kanal) ayrı ayrı çalıştırıldığında
4 ortak kanal (`moire`, `dct_jpeg`, `residual`, `wavelet`) iki kez hesaplanır.
`UnifiedAnalyzer` 15 benzersiz kanalı **tek bir geçişte** (isteğe bağlı olarak
deterministik paralel ThreadPool ile) yalnızca bir kez çalıştırır, izole
kopyalarını iki ayrı füzyon hattına aktarır ve çapraz hakem kararı üretir.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from . import channels as _channels
from . import heatmap
from .base import BaseChannel, kanal_olustur
from .calibration import CalibrationProfile, kalibrasyon_yukle
from .deepfake import DeepfakeRaporu, DeepfakeSuzgeci
from .engine import PadEngine
from .io_utils import baglam_olustur
from .types import (
    KARAR_INCELE,
    KARAR_KABUL,
    KARAR_RED,
    MODEL_VERSION,
    SALDIRI_EKRAN_REPLAY,
    TOOL_NAME,
    AnalysisContext,
    ChannelResult,
    PadReport,
)

_KARAR_ONCELIK = {KARAR_KABUL: 0, KARAR_INCELE: 1, KARAR_RED: 2}


def _kopya_sonuc(r: ChannelResult) -> ChannelResult:
    return replace(r, metrics=dict(r.metrics), evidence=list(r.evidence))


def _birlesik_hukum(pad_rapor: PadReport, df_rapor: DeepfakeRaporu) -> tuple[float, str, str, str]:
    risk = float(round(max(pad_rapor.risk_score, df_rapor.risk), 1))
    karar = max(
        (pad_rapor.decision, df_rapor.karar),
        key=lambda k: _KARAR_ONCELIK.get(k, 0),
    )
    if karar == KARAR_KABUL:
        return (
            risk,
            karar,
            "temiz",
            (
                f"Hem PAD ({pad_rapor.risk_score:.0f}/100) hem 5 katmanlı deepfake süzgeci "
                f"({df_rapor.risk:.0f}/100) kabul sınırları içinde. Model kullanılmadı."
            ),
        )
    if (
        pad_rapor.attack_type == SALDIRI_EKRAN_REPLAY
        or df_rapor.pad.attack_type == SALDIRI_EKRAN_REPLAY
    ):
        return (
            risk,
            karar,
            "ekran_replay_baskin",
            (
                f"Ekrandan yeniden yakalama (moiré) imzası baskın "
                f"(PAD {pad_rapor.risk_score:.0f}/100, Deepfake {df_rapor.risk:.0f}/100). "
                "Yeniden yakalama üretim izlerini de taklit edebileceği için birincil bulgu replay'dir."
            ),
        )
    if df_rapor.karar != KARAR_KABUL and pad_rapor.decision == KARAR_KABUL:
        return (
            risk,
            karar,
            "deepfake_uretim",
            (
                f"PAD temiz ({pad_rapor.risk_score:.0f}/100), ancak deepfake süzgeci "
                f"({df_rapor.risk:.0f}/100) üretim/düzenleme izi buldu."
            ),
        )
    if pad_rapor.decision != KARAR_KABUL and df_rapor.karar == KARAR_KABUL:
        return (
            risk,
            karar,
            "sunum_saldirisi",
            (
                f"Deepfake süzgeci temiz ({df_rapor.risk:.0f}/100), ancak PAD motoru "
                f"({pad_rapor.risk_score:.0f}/100) sunum saldırısı şüphesi bildirdi "
                f"({pad_rapor.attack_type})."
            ),
        )
    return (
        risk,
        karar,
        "coklu_suphe",
        (
            f"Her iki iş yükü de risk bildirdi (PAD {pad_rapor.risk_score:.0f}/100, "
            f"Deepfake {df_rapor.risk:.0f}/100); insan incelemesi önerilir."
        ),
    )


@dataclass
class UnifiedReport:
    """Tek geçişli PAD + Deepfake birleşik raporu."""

    pad: PadReport
    deepfake: DeepfakeRaporu
    birlesik_risk: float
    birlesik_karar: str
    birincil_bulgu: str
    aciklama: str
    elapsed_ms: float
    benzersiz_kanal_sayisi: int
    heatmap_array: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_contract(self) -> dict[str, Any]:
        return {
            "arac": TOOL_NAME,
            "model_surumu": MODEL_VERSION,
            "model_kullanildi": False,
            "kaynak": self.pad.kaynak,
            "birlesik": {
                "risk_skoru": round(self.birlesik_risk, 1),
                "karar": self.birlesik_karar,
                "birincil_bulgu": self.birincil_bulgu,
                "aciklama": self.aciklama,
                "islem_suresi_ms": round(self.elapsed_ms, 2),
                "benzersiz_kanal_sayisi": self.benzersiz_kanal_sayisi,
                "ortak_kanal_tekrari_onlendi": True,
            },
            "pad": self.pad.to_contract(),
            "deepfake": self.deepfake.to_contract(),
        }


class UnifiedAnalyzer:
    """
    15 benzersiz kanalı tek geçişte çalıştıran birleşik analizör.

    Hem `PadEngine` hem `DeepfakeSuzgeci` çıktılarını tek tek çalıştırılmış
    gibi bit-for-bit aynı skorlarla üretir.
    """

    def __init__(
        self,
        profil: CalibrationProfile | str | os.PathLike[str] | None = None,
        paralel: bool = True,
        max_workers: int | None = None,
    ) -> None:
        if isinstance(profil, (str, os.PathLike)):
            self.profil: CalibrationProfile | None = kalibrasyon_yukle(profil)
        else:
            self.profil = profil.validate() if profil is not None else None
        self.pad_engine = PadEngine(profil=self.profil, paralel=False)
        self.deepfake_suzgeci = DeepfakeSuzgeci(profil=self.profil, paralel=False)
        self.pad_sira = list(_channels.VARSAYILAN_SIRA)
        self.deepfake_sira = list(_channels.DEEPFAKE_SIRA)
        self.benzersiz_sira = list(dict.fromkeys(self.pad_sira + self.deepfake_sira))
        self.kanallar: dict[str, BaseChannel] = {
            ad: kanal_olustur(ad) for ad in self.benzersiz_sira
        }
        self.paralel = bool(paralel)
        self.max_workers = max_workers

    def _tek_gecis(self, ctx: AnalysisContext) -> dict[str, ChannelResult]:
        if self.paralel and len(self.benzersiz_sira) > 1:
            workers = self.max_workers or min(4, len(self.benzersiz_sira))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    (ad, pool.submit(self.kanallar[ad].analyze, ctx)) for ad in self.benzersiz_sira
                ]
                return {ad: fut.result() for ad, fut in futures}
        return {ad: self.kanallar[ad].analyze(ctx) for ad in self.benzersiz_sira}

    def calistir(
        self,
        ctx: AnalysisContext,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
    ) -> UnifiedReport:
        t0 = time.perf_counter()
        sonuc_haritasi = self._tek_gecis(ctx)
        kanal_sure_ms = (time.perf_counter() - t0) * 1000.0

        pad_sonuclar = [_kopya_sonuc(sonuc_haritasi[ad]) for ad in self.pad_sira]
        df_sonuclar = [_kopya_sonuc(sonuc_haritasi[ad]) for ad in self.deepfake_sira]

        pad_rapor = self.pad_engine.calistir_sonuclardan(ctx, pad_sonuclar, kanal_sure_ms)
        df_rapor = self.deepfake_suzgeci.calistir_sonuclardan(ctx, df_sonuclar, kanal_sure_ms)

        birincil = ctx.primary.bgr
        p_heat = pad_rapor.heatmap_array
        d_heat = df_rapor.pad.heatmap_array
        if p_heat is not None and d_heat is not None:
            heat = np.maximum(p_heat, d_heat).astype(np.float32)
        else:
            heat = p_heat if p_heat is not None else d_heat

        if heat is not None:
            if isi_haritasi_yolu:
                cv2.imwrite(isi_haritasi_yolu, heatmap.kapla(birincil, heat, alpha=0.55))
            if pano_yolu:
                cv2.imwrite(pano_yolu, heatmap.rapor_gorseli(birincil, heat, pad_rapor))

        birlesik_risk, birlesik_karar, birincil_bulgu, aciklama = _birlesik_hukum(
            pad_rapor, df_rapor
        )
        toplam_sure_ms = (time.perf_counter() - t0) * 1000.0
        return UnifiedReport(
            pad=pad_rapor,
            deepfake=df_rapor,
            birlesik_risk=birlesik_risk,
            birlesik_karar=birlesik_karar,
            birincil_bulgu=birincil_bulgu,
            aciklama=aciklama,
            elapsed_ms=toplam_sure_ms,
            benzersiz_kanal_sayisi=len(self.benzersiz_sira),
            heatmap_array=heat,
        )

    def dosya(
        self,
        yol: str,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
        max_kare: int = 60,
        atlama: int = 1,
    ) -> UnifiedReport:
        ctx = baglam_olustur(yol, max_kare=max_kare, atlama=atlama)
        return self.calistir(ctx, isi_haritasi_yolu=isi_haritasi_yolu, pano_yolu=pano_yolu)


BirlesikAnalizor = UnifiedAnalyzer
