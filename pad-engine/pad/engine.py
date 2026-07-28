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

import time

import cv2
import numpy as np

from . import channels as _channels  # kanal kayıtlarını tetikler
from . import fusion, heatmap
from .base import BaseChannel, kanal_olustur, kayitli_kanallar
from .io_utils import baglam_olustur
from .types import AnalysisContext, PadReport


class PadEngine:
    """Seçili analiz kanallarını sırayla çalıştırır ve raporu birleştirir."""

    def __init__(
        self,
        kanallar: list[str] | None = None,
        agirliklar: dict[str, float] | None = None,
    ) -> None:
        # Varsayılan, KAYITLI TÜM kanallar değil `VARSAYILAN_SIRA`dır: kayıt
        # defteri deepfake süzgecinin kanallarını da içerir (bkz.
        # channels.DEEPFAKE_SIRA) ve onlar PAD kararına karışmamalıdır.
        adlar = kanallar or list(_channels.VARSAYILAN_SIRA)
        bilinmeyen = [a for a in adlar if a not in kayitli_kanallar()]
        if bilinmeyen:
            raise ValueError(f"bilinmeyen kanal(lar): {bilinmeyen}")
        self.kanallar: list[BaseChannel] = [kanal_olustur(a) for a in adlar]
        self.agirliklar = agirliklar

    # --- çekirdek --------------------------------------------------------
    def calistir(
        self,
        ctx: AnalysisContext,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
    ) -> PadReport:
        t0 = time.perf_counter()
        sonuclar = []
        for kanal in self.kanallar:
            # requires_video olan kanallar tek karede otomatik atlanır
            # (BaseChannel.analyze bunu düşük güvenli sonuçla zaten işaretler)
            sonuclar.append(kanal.analyze(ctx))
        sure_ms = (time.perf_counter() - t0) * 1000.0

        rapor = fusion.rapor_olustur(sonuclar, ctx.kaynak, sure_ms, agirliklar=self.agirliklar)

        # ısı haritası birleştir ve gerekirse yaz
        birincil = ctx.primary.bgr
        heat = heatmap.harmanla(sonuclar, birincil.shape[:2])
        if isi_haritasi_yolu:
            kapli = heatmap.kapla(birincil, heat, alpha=0.55)
            cv2.imwrite(isi_haritasi_yolu, kapli)
            rapor.heatmap_path = isi_haritasi_yolu
        if pano_yolu:
            pano = heatmap.rapor_gorseli(birincil, heat, rapor)
            cv2.imwrite(pano_yolu, pano)
            if not rapor.heatmap_path:
                rapor.heatmap_path = pano_yolu
        self._son_heat = heat  # demo/servis erişebilsin
        return rapor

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
