"""
Toplu klasör adli tarayıcısı (JSONL + CSV çıktı, hata izolasyonlu).

Tek bir bozuk görüntü/video tüm taramayı düşürmez; her dosya için deterministik
sıralı kayıt üretilir ve SHA-256 parmak iziyle birlikte raporlanır.
"""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .deepfake import DeepfakeSuzgeci
from .engine import PadEngine
from .io_utils import GORUNTU_UZANTILARI, VIDEO_UZANTILARI, baglam_olustur
from .unified import UnifiedAnalyzer

MEDYA_UZANTILARI = GORUNTU_UZANTILARI | VIDEO_UZANTILARI
_TL = threading.local()


@dataclass
class BatchItemResult:
    dosya: str
    durum: str  # "ok" | "hata"
    mod: str
    risk_skoru: float | None = None
    karar: str = ""
    saldiri_turu: str = ""
    guven: float | None = None
    sure_ms: float = 0.0
    sha256: str = ""
    hata: str | None = None
    sozlesme: dict[str, Any] = field(default_factory=dict)

    def csv_satiri(self) -> dict[str, Any]:
        return {
            "dosya": self.dosya,
            "durum": self.durum,
            "mod": self.mod,
            "risk_skoru": "" if self.risk_skoru is None else round(self.risk_skoru, 2),
            "karar": self.karar,
            "saldiri_turu": self.saldiri_turu,
            "guven": "" if self.guven is None else round(self.guven, 3),
            "sure_ms": round(self.sure_ms, 2),
            "sha256": self.sha256,
            "hata": self.hata or "",
        }


@dataclass
class BatchSummary:
    toplam: int
    basarili: int
    hatali: int
    karar_dagilimi: dict[str, int]
    sure_ms: float
    sonuclar: list[BatchItemResult]


def dosyalari_topla(
    hedef: str | os.PathLike[str], max_dosya: int | None = None
) -> list[Path]:
    p = Path(hedef)
    if not p.exists():
        raise FileNotFoundError(f"hedef bulunamadı: {p}")
    if p.is_file():
        return [p]
    dosyalar = sorted(
        d for d in p.rglob("*") if d.is_file() and d.suffix.lower() in MEDYA_UZANTILARI
    )
    if max_dosya is not None and max_dosya > 0:
        dosyalar = dosyalar[:max_dosya]
    return dosyalar


def _analizor_al(mod: str, profil: str | None):
    anahtar = (mod, profil or "")
    onbellek = getattr(_TL, "analizorler", None)
    if onbellek is None:
        onbellek = {}
        _TL.analizorler = onbellek
    if anahtar not in onbellek:
        if mod == "pad":
            onbellek[anahtar] = PadEngine(profil=profil)
        elif mod == "deepfake":
            onbellek[anahtar] = DeepfakeSuzgeci(profil=profil)
        elif mod == "tam":
            # Dosya düzeyinde paralellik açıkken iç içe thread patlamasını önle.
            onbellek[anahtar] = UnifiedAnalyzer(profil=profil, paralel=False)
        else:
            raise ValueError(f"desteklenmeyen tarama modu: {mod!r}")
    return onbellek[anahtar]


def _tek_dosya_tara(
    yol: Path, mod: str, profil: str | None, max_kare: int
) -> BatchItemResult:
    t0 = time.perf_counter()
    try:
        ctx = baglam_olustur(str(yol), max_kare=max_kare)
        sha = str(ctx.meta.get("sha256", ""))
        analizor = _analizor_al(mod, profil)
        rapor = analizor.calistir(ctx)
        sure_ms = (time.perf_counter() - t0) * 1000.0
        if mod == "pad":
            return BatchItemResult(
                dosya=str(yol),
                durum="ok",
                mod=mod,
                risk_skoru=float(rapor.risk_score),
                karar=rapor.decision,
                saldiri_turu=rapor.attack_type,
                guven=float(rapor.confidence),
                sure_ms=sure_ms,
                sha256=sha,
                sozlesme=rapor.to_contract(),
            )
        if mod == "deepfake":
            return BatchItemResult(
                dosya=str(yol),
                durum="ok",
                mod=mod,
                risk_skoru=float(rapor.risk),
                karar=rapor.karar,
                saldiri_turu=rapor.pad.attack_type,
                guven=float(rapor.pad.confidence),
                sure_ms=sure_ms,
                sha256=sha,
                sozlesme=rapor.to_contract(),
            )
        return BatchItemResult(
            dosya=str(yol),
            durum="ok",
            mod=mod,
            risk_skoru=float(rapor.birlesik_risk),
            karar=rapor.birlesik_karar,
            saldiri_turu=rapor.birincil_bulgu,
            guven=float(max(rapor.pad.confidence, rapor.deepfake.pad.confidence)),
            sure_ms=sure_ms,
            sha256=sha,
            sozlesme=rapor.to_contract(),
        )
    except Exception as exc:
        return BatchItemResult(
            dosya=str(yol),
            durum="hata",
            mod=mod,
            sure_ms=(time.perf_counter() - t0) * 1000.0,
            hata=f"{type(exc).__name__}: {exc}",
            sozlesme={"dosya": str(yol), "durum": "hata", "mod": mod, "hata": f"{type(exc).__name__}: {exc}"},
        )


def klasor_tara(
    hedef: str | os.PathLike[str],
    *,
    mod: str = "deepfake",
    profil: str | os.PathLike[str] | None = None,
    jsonl_yolu: str | os.PathLike[str] | None = None,
    csv_yolu: str | os.PathLike[str] | None = None,
    max_kare: int = 30,
    max_dosya: int | None = None,
    paralel: int = 1,
) -> BatchSummary:
    if mod not in ("pad", "deepfake", "tam"):
        raise ValueError(f"mod 'pad', 'deepfake' veya 'tam' olmalıdır: {mod!r}")
    dosyalar = dosyalari_topla(hedef, max_dosya=max_dosya)
    profil_str = str(profil) if profil is not None else None
    t0 = time.perf_counter()

    if paralel > 1 and len(dosyalar) > 1:
        with ThreadPoolExecutor(max_workers=paralel) as pool:
            futures = [
                pool.submit(_tek_dosya_tara, d, mod, profil_str, max_kare) for d in dosyalar
            ]
            sonuclar = [fut.result() for fut in futures]
    else:
        sonuclar = [_tek_dosya_tara(d, mod, profil_str, max_kare) for d in dosyalar]

    toplam_sure = (time.perf_counter() - t0) * 1000.0
    basarili = sum(1 for r in sonuclar if r.durum == "ok")
    hatali = len(sonuclar) - basarili
    dagilim: dict[str, int] = {}
    for r in sonuclar:
        if r.durum == "ok":
            dagilim[r.karar] = dagilim.get(r.karar, 0) + 1

    if jsonl_yolu:
        jp = Path(jsonl_yolu)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with jp.open("w", encoding="utf-8") as f:
            for r in sonuclar:
                kayit = dict(r.sozlesme)
                if r.sha256 and "sha256" not in kayit:
                    kayit["sha256"] = r.sha256
                f.write(json.dumps(kayit, ensure_ascii=False) + "\n")

    if csv_yolu:
        cp = Path(csv_yolu)
        cp.parent.mkdir(parents=True, exist_ok=True)
        alanlar = [
            "dosya",
            "durum",
            "mod",
            "risk_skoru",
            "karar",
            "saldiri_turu",
            "guven",
            "sure_ms",
            "sha256",
            "hata",
        ]
        with cp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=alanlar)
            w.writeheader()
            for r in sonuclar:
                w.writerow(r.csv_satiri())

    return BatchSummary(
        toplam=len(sonuclar),
        basarili=basarili,
        hatali=hatali,
        karar_dagilimi=dagilim,
        sure_ms=toplam_sure,
        sonuclar=sonuclar,
    )
