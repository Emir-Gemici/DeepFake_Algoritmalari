"""
PadEngine — kanalları çalıştırıp tek bir PadReport üreten orkestratör.

Kullanım:
    from pad.engine import PadEngine
    motor = PadEngine()
    rapor = motor.analiz_et_dosya("ornek.png", pano_yolu="pano.png")
    print(rapor.risk_score, rapor.decision)
    disari = rapor.to_contract()   # tüketici orkestratör için ortak JSON
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import channels as _channels  # kanal kayıtlarını tetikler
from . import fusion, heatmap
from .base import BaseChannel, kanal_olustur, kayitli_kanallar
from .calibration import CalibrationProfile, kalibrasyon_yukle
from .io_utils import baglam_olustur
from .types import AnalysisContext, ChannelResult, PadReport


class PadEngine:
    """Seçili analiz kanallarını sırayla veya paralel çalıştırır ve raporu birleştirir."""

    def __init__(
        self,
        kanallar: list[str] | None = None,
        agirliklar: dict[str, float] | None = None,
        profil: CalibrationProfile | str | os.PathLike[str] | None = None,
        paralel: bool = False,
        max_workers: int | None = None,
    ) -> None:
        # Varsayılan, KAYITLI TÜM kanallar değil `VARSAYILAN_SIRA`dır: kayıt
        # defteri deepfake süzgecinin kanallarını da içerir (bkz.
        # channels.DEEPFAKE_SIRA) ve onlar PAD kararına karışmamalıdır.
        adlar = kanallar or list(_channels.VARSAYILAN_SIRA)
        bilinmeyen = [a for a in adlar if a not in kayitli_kanallar()]
        if bilinmeyen:
            raise ValueError(f"bilinmeyen kanal(lar): {bilinmeyen}")
        if isinstance(profil, (str, os.PathLike)):
            self.profil: CalibrationProfile | None = kalibrasyon_yukle(profil)
        else:
            self.profil = profil.validate() if profil is not None else None
        self.kanallar: list[BaseChannel] = [kanal_olustur(a) for a in adlar]
        self.paralel = bool(paralel)
        self.max_workers = max_workers
        if agirliklar is not None:
            self.agirliklar: dict[str, float] = dict(agirliklar)
        elif self.profil is not None:
            self.agirliklar = dict(self.profil.pad.weights)
        else:
            self.agirliklar = dict(fusion.VARSAYILAN_AGIRLIKLAR)
        if self.profil is not None:
            self.esik_supheli = self.profil.pad.threshold_suspicious
            self.esik_yuksek = self.profil.pad.threshold_high_risk
            self.min_ret_guveni = self.profil.pad.min_reject_confidence
        else:
            self.esik_supheli = fusion.ESIK_SUPHELI
            self.esik_yuksek = fusion.ESIK_YUKSEK
            self.min_ret_guveni = fusion.MIN_RET_GUVENI

    def _kanallari_calistir(self, ctx: AnalysisContext) -> list[ChannelResult]:
        # requires_video olan kanallar tek karede otomatik atlanır.
        # Paralel çalıştırmada sonuçlar kanonik kanal sırasında toplanır,
        # böylece füzyon sonucu sıralı çalıştırmayla bit-for-bit aynıdır.
        if self.paralel and len(self.kanallar) > 1:
            workers = self.max_workers or min(4, len(self.kanallar))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(kanal.analyze, ctx) for kanal in self.kanallar]
                return [fut.result() for fut in futures]
        return [kanal.analyze(ctx) for kanal in self.kanallar]

    def calistir_sonuclardan(
        self,
        ctx: AnalysisContext,
        sonuclar: list[ChannelResult],
        sure_ms: float,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
    ) -> PadReport:
        rapor = fusion.rapor_olustur(
            sonuclar,
            ctx.kaynak,
            sure_ms,
            agirliklar=self.agirliklar,
            esik_supheli=self.esik_supheli,
            esik_yuksek=self.esik_yuksek,
            min_ret_guveni=self.min_ret_guveni,
        )

        # ısı haritası birleştir ve gerekirse yaz
        birincil = ctx.primary.bgr
        heat = heatmap.harmanla(sonuclar, birincil.shape[:2], agirliklar=self.agirliklar)
        rapor.heatmap_array = heat
        if isi_haritasi_yolu:
            kapli = heatmap.kapla(birincil, heat, alpha=0.55)
            cv2.imwrite(isi_haritasi_yolu, kapli)
            rapor.heatmap_path = isi_haritasi_yolu
        if pano_yolu:
            pano = heatmap.rapor_gorseli(birincil, heat, rapor)
            cv2.imwrite(pano_yolu, pano)
            if not rapor.heatmap_path:
                rapor.heatmap_path = pano_yolu
        self._son_heat = heat  # geriye dönük uyumluluk
        return rapor

    # --- çekirdek --------------------------------------------------------
    def calistir(
        self,
        ctx: AnalysisContext,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
    ) -> PadReport:
        t0 = time.perf_counter()
        sonuclar = self._kanallari_calistir(ctx)
        sure_ms = (time.perf_counter() - t0) * 1000.0
        return self.calistir_sonuclardan(
            ctx,
            sonuclar,
            sure_ms,
            isi_haritasi_yolu=isi_haritasi_yolu,
            pano_yolu=pano_yolu,
        )

    # --- kolaylık --------------------------------------------------------
    def analiz_et_dosya(
        self,
        yol: str,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
        max_kare: int = 60,
        atlama: int = 1,
    ) -> PadReport:
        ctx = baglam_olustur(yol, max_kare=max_kare, atlama=atlama)
        return self.calistir(ctx, isi_haritasi_yolu=isi_haritasi_yolu, pano_yolu=pano_yolu)

    def son_isi_haritasi(self) -> np.ndarray | None:
        return getattr(self, "_son_heat", None)
