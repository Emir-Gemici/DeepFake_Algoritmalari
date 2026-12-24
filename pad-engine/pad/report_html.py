"""
Bağımsız, çevrimdışı (sıfır CDN/dış bağımlılık) etkileşimli adli HTML raporu üretici.

Güvenlik: Tüm dinamik metin alanları (dosya adı, SHA-256, kanıt cümleleri,
hata mesajları, JSON çıktısı) `html.escape()` ile kaçışlanır; XSS içermez.
"""

from __future__ import annotations

import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import heatmap
from .deepfake import DeepfakeRaporu
from .io_utils import png_base64
from .types import KARAR_INCELE, KARAR_KABUL, MODEL_VERSION, PadReport
from .unified import UnifiedReport


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _karar_sinif(karar: str) -> str:
    if karar == KARAR_KABUL:
        return "ok"
    if karar == KARAR_INCELE:
        return "warn"
    return "bad"


def _slider_bolumu(bgr: np.ndarray | None, heat: np.ndarray | None) -> str:
    if bgr is None or heat is None:
        return ""
    try:
        orig_b64 = png_base64(bgr)
        heat_b64 = png_base64(heatmap.kapla(bgr, heat, alpha=0.55))
    except Exception:
        return ""
    return f"""
<section class="card">
  <h2>Orijinal ↔ Isı Haritası Karşılaştırma</h2>
  <div class="compare-wrap">
    <img src="data:image/png;base64,{orig_b64}" alt="Orijinal görüntü">
    <img id="overlay-img" class="overlay" src="data:image/png;base64,{heat_b64}" alt="Isı haritası">
  </div>
  <label class="slider-row">
    <span>Orijinal</span>
    <input type="range" id="wipe-slider" min="0" max="100" value="55">
    <span>Isı Haritası</span>
  </label>
</section>
<script>
(function(){{
  var s = document.getElementById("wipe-slider");
  var o = document.getElementById("overlay-img");
  if(!s || !o) return;
  function upd(){{ o.style.clipPath = "inset(0 0 0 " + (100 - Number(s.value)) + "%)"; }}
  s.addEventListener("input", upd);
  upd();
}})();
</script>"""


def _katman_tablosu(df: DeepfakeRaporu | None) -> str:
    if df is None:
        return ""
    satirlar = []
    for i, k in enumerate(df.katmanlar, start=1):
        if not k.olculdu:
            rozet = '<span class="badge muted">ölçülemedi</span>'
            skor_str = "—"
        elif k.takildi:
            rozet = '<span class="badge bad">TAKILDI</span>'
            skor_str = f"{k.skor:.2f}"
        else:
            rozet = '<span class="badge ok">geçti</span>'
            skor_str = f"{k.skor:.2f}"
        satirlar.append(
            f"<tr><td>{i}. {_esc(k.baslik)}</td>"
            f"<td class='mono'>{skor_str}</td>"
            f"<td class='mono'>{k.guven:.2f}</td>"
            f"<td>{rozet}</td>"
            f"<td>{_esc(k.kanit)}</td></tr>"
        )
    return f"""
<section class="card">
  <h2>5 Katmanlı Deepfake Süzgeci</h2>
  <table>
    <thead><tr><th>Katman</th><th>Skor</th><th>Güven</th><th>Durum</th><th>Kanıt</th></tr></thead>
    <tbody>{''.join(satirlar)}</tbody>
  </table>
</section>"""


def _kanal_tablosu(baslik: str, kanallar: list) -> str:
    satirlar = []
    for c in kanallar:
        ham = c.metrics.get("ham_skor", c.attack_score)
        taban = c.metrics.get("temiz_taban")
        katki = c.metrics.get("taban_ustu_katki")
        taban_str = "—" if taban is None else f"{float(taban):.2f}"
        katki_str = "—" if katki is None else f"{float(katki):.2f}"
        not_str = _esc(c.error) if c.error else (_esc(c.evidence[0]) if c.evidence else "")
        satirlar.append(
            f"<tr><td class='mono'>{_esc(c.name)}</td>"
            f"<td class='mono'>{float(ham):.3f}</td>"
            f"<td class='mono'>{taban_str}</td>"
            f"<td class='mono'>{katki_str}</td>"
            f"<td class='mono'>{c.confidence:.2f}</td>"
            f"<td class='mono'>{c.elapsed_ms:.0f} ms</td>"
            f"<td>{not_str}</td></tr>"
        )
    return f"""
<section class="card">
  <h2>{_esc(baslik)}</h2>
  <table>
    <thead><tr><th>Kanal</th><th>Ham</th><th>Taban</th><th>Katkı</th><th>Güven</th><th>Süre</th><th>Kanıt / Hata</th></tr></thead>
    <tbody>{''.join(satirlar)}</tbody>
  </table>
</section>"""


def html_rapor_uret(
    rapor: PadReport | DeepfakeRaporu | UnifiedReport,
    bgr: np.ndarray | None = None,
    *,
    sha256: str = "",
    profil_adi: str = "",
) -> str:
    """Rapor nesnesinden tek dosyalık çevrimdışı HTML adli rapor üretir."""
    zaman = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sozlesme_json = json.dumps(rapor.to_contract(), ensure_ascii=False, indent=2)

    df_obj: DeepfakeRaporu | None = None
    if isinstance(rapor, UnifiedReport):
        kaynak = rapor.pad.kaynak
        ana_risk = rapor.birlesik_risk
        ana_karar = rapor.birlesik_karar
        ana_tur = rapor.birincil_bulgu
        ana_aciklama = rapor.aciklama
        heat = rapor.heatmap_array
        df_obj = rapor.deepfake
        ozet_kartlar = f"""
<div class="grid-3">
  <div class="stat"><div class="lbl">Birleşik Risk</div><div class="val">{rapor.birlesik_risk:.0f}/100</div><span class="badge {_karar_sinif(rapor.birlesik_karar)}">{_esc(rapor.birlesik_karar)}</span></div>
  <div class="stat"><div class="lbl">PAD Motoru</div><div class="val">{rapor.pad.risk_score:.0f}/100</div><span class="badge {_karar_sinif(rapor.pad.decision)}">{_esc(rapor.pad.decision)}</span> <span class="mono">{_esc(rapor.pad.attack_type)}</span></div>
  <div class="stat"><div class="lbl">Deepfake Süzgeci</div><div class="val">{rapor.deepfake.risk:.0f}/100</div><span class="badge {_karar_sinif(rapor.deepfake.karar)}">{_esc(rapor.deepfake.karar)}</span> <span class="mono">{_esc(rapor.deepfake.pad.attack_type)}</span></div>
</div>"""
        kanal_html = _kanal_tablosu("PAD Kanalları (11)", rapor.pad.channels) + _kanal_tablosu(
            "Deepfake Süzgeci Kanalları (8)", rapor.deepfake.pad.channels
        )
    elif isinstance(rapor, DeepfakeRaporu):
        kaynak = rapor.pad.kaynak
        ana_risk = rapor.risk
        ana_karar = rapor.karar
        ana_tur = rapor.pad.attack_type
        ana_aciklama = rapor.pad.explanation
        heat = rapor.pad.heatmap_array
        df_obj = rapor
        ozet_kartlar = f"""
<div class="grid-2">
  <div class="stat"><div class="lbl">Deepfake Risk Skoru</div><div class="val">{ana_risk:.0f}/100</div><span class="badge {_karar_sinif(ana_karar)}">{_esc(ana_karar)}</span></div>
  <div class="stat"><div class="lbl">Bulgu / Güven</div><div class="val">{_esc(ana_tur)}</div><span class="mono">güven {rapor.pad.confidence:.2f} · {rapor.pad.elapsed_ms:.0f} ms</span></div>
</div>"""
        kanal_html = _kanal_tablosu("Deepfake Süzgeci Kanalları", rapor.pad.channels)
    else:
        kaynak = rapor.kaynak
        ana_risk = rapor.risk_score
        ana_karar = rapor.decision
        ana_tur = rapor.attack_type
        ana_aciklama = rapor.explanation
        heat = rapor.heatmap_array
        ozet_kartlar = f"""
<div class="grid-2">
  <div class="stat"><div class="lbl">PAD Risk Skoru</div><div class="val">{ana_risk:.0f}/100</div><span class="badge {_karar_sinif(ana_karar)}">{_esc(ana_karar)}</span></div>
  <div class="stat"><div class="lbl">Saldırı Türü / Güven</div><div class="val">{_esc(ana_tur)}</div><span class="mono">güven {rapor.confidence:.2f} · {rapor.elapsed_ms:.0f} ms</span></div>
</div>"""
        kanal_html = _kanal_tablosu("PAD Analiz Kanalları", rapor.channels)

    meta_satir = (
        f"<span><strong>Dosya:</strong> {_esc(kaynak)}</span>"
        f"<span><strong>Sürüm:</strong> v{_esc(MODEL_VERSION)}</span>"
        f"<span><strong>Model:</strong> Kullanılmadı (deterministik)</span>"
        f"<span><strong>Tarih:</strong> {_esc(zaman)}</span>"
    )
    if profil_adi:
        meta_satir += f"<span><strong>Profil:</strong> {_esc(profil_adi)}</span>"
    if sha256:
        meta_satir += f"<span class='mono'><strong>SHA-256:</strong> {_esc(sha256)}</span>"

    return f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAD Engine Adli Rapor — {_esc(os.path.basename(kaynak) if kaynak else 'analiz')}</title>
<style>
:root{{--bg:#EDF0EE;--surface:#F7F9F8;--ink:#0F1E22;--muted:#5C6E70;--line:#C8D2D0;--accent:#A5522A;--ok:#2F6F68;--warn:#B88022;--bad:#A53B2A}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0A1418;--surface:#101F25;--ink:#E2EAE8;--muted:#8CA1A3;--line:#22383F;--accent:#D07C4A;--ok:#62A79C;--warn:#D7A74E;--bad:#DC6E5A}}}}
*{{box-sizing:border-box}}
body{{margin:0;padding:1.5rem;background:var(--bg);color:var(--ink);font-family:"Segoe UI",system-ui,sans-serif;line-height:1.45}}
.wrap{{max-width:1120px;margin:0 auto;display:grid;gap:1rem}}
header{{border-bottom:2px solid var(--accent);padding-bottom:.8rem}}
h1{{margin:0;font-family:Georgia,serif;font-weight:400;font-size:1.7rem}}
h2{{margin:0 0 .7rem;font-family:Georgia,serif;font-weight:400;font-size:1.2rem}}
.meta{{display:flex;flex-wrap:wrap;gap:.4rem 1.2rem;margin-top:.5rem;color:var(--muted);font-size:.82rem}}
.card{{background:var(--surface);border:1px solid var(--line);border-radius:3px;padding:1rem}}
.grid-2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:.8rem}}
.grid-3{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.8rem}}
.stat{{background:var(--surface);border:1px solid var(--line);border-radius:3px;padding:.9rem}}
.lbl{{font-size:.72rem;text-transform:uppercase;letter-spacing:.14em;color:var(--muted)}}
.val{{font-family:Georgia,serif;font-size:1.9rem;margin:.25rem 0}}
.badge{{display:inline-block;padding:.15rem .5rem;border-radius:2px;font-family:Consolas,monospace;font-size:.74rem;letter-spacing:.08em;color:#fff}}
.badge.ok{{background:var(--ok)}} .badge.warn{{background:var(--warn)}} .badge.bad{{background:var(--bad)}} .badge.muted{{background:var(--muted)}}
.mono{{font-family:Consolas,ui-monospace,monospace;font-size:.82rem}}
table{{width:100%;border-collapse:collapse;font-size:.86rem}}
th,td{{padding:.45rem .5rem;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{font-size:.72rem;text-transform:uppercase;letter-spacing:.1em;color:var(--muted)}}
.compare-wrap{{position:relative;max-width:680px;margin:0 auto;overflow:hidden;border:1px solid var(--line)}}
.compare-wrap img{{display:block;width:100%;height:auto}}
.compare-wrap img.overlay{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}}
.slider-row{{display:flex;align-items:center;gap:.8rem;max-width:680px;margin:.6rem auto 0;font-size:.8rem;color:var(--muted)}}
.slider-row input{{flex:1}}
pre{{background:var(--bg);border:1px solid var(--line);padding:.8rem;overflow:auto;font-size:.78rem;max-height:420px}}
footer{{color:var(--muted);font-size:.78rem;border-top:1px solid var(--line);padding-top:.7rem}}
@media print{{body{{background:#fff;color:#000;padding:.4rem}}.slider-row{{display:none}}}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>PAD Engine · Modelsiz Adli Analiz Raporu</h1>
    <div class="meta">{meta_satir}</div>
  </header>
  {ozet_kartlar}
  <section class="card">
    <h2>Karar Özeti</h2>
    <p>{_esc(ana_aciklama)}</p>
  </section>
  {_slider_bolumu(bgr, heat)}
  {_katman_tablosu(df_obj)}
  {kanal_html}
  <section class="card">
    <details>
      <summary>Ham JSON Sözleşmesi (<code>to_contract()</code>)</summary>
      <pre>{_esc(sozlesme_json)}</pre>
    </details>
  </section>
  <footer>
    <strong>Dürüstlük Notu:</strong> Bu rapor %100 modelsiz, deterministik ve açıklanabilir matematiksel
    süzgeçlerle üretilmiştir. Varsayılan sentetik eşikler saha doğruluğu değildir; gerçek veriyle kalibrasyon önerilir.
  </footer>
</div>
</body>
</html>
"""


def html_rapor_yaz(
    rapor: PadReport | DeepfakeRaporu | UnifiedReport,
    yol: str | os.PathLike[str],
    bgr: np.ndarray | None = None,
    *,
    sha256: str = "",
    profil_adi: str = "",
) -> Path:
    hedef = Path(yol)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    icerik = html_rapor_uret(rapor, bgr=bgr, sha256=sha256, profil_adi=profil_adi)
    hedef.write_text(icerik, encoding="utf-8")
    return hedef
