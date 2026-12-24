"""
Deepfake matematiksel süzgecinin değerlendirmesi — ROC/AUC, EER, ACER.

Sentetik setler ve gerçek veri setleri (`FaceForensics++`, `Celeb-DF`,
`GenImage`, `CASIA-FASD`, CSV manifest, iki dizin) aynı adaptör üzerinden
okunur. Raporlarda sentetik vs. gerçek ayrımı, kanal/katman bazlı ROC-AUC ve
güven dağılımları açıkça üretilir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pad.deepfake import KATMANLAR, DeepfakeSuzgeci  # noqa: E402
from tools.datasets import DESTEKLENEN_FORMATLAR, veri_kumesi_yukle  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MUREKKEP = "#0F1E22"
BAKIR = "#A5522A"
PATINA = "#2F6F68"
KAGIT = "#EDF0EE"
UYARI_SENTETIK = (
    "SENTETİK değerlendirme seti — gerçek deepfake verisinde başarım farklı olur. "
    "Bu sayılar ayırt etme yeteneğinin göstergesidir, saha doğruluğu değildir."
)
UYARI_GERCEK = (
    "GERÇEK veri seti değerlendirmesi — sonuçlar yalnızca bu veri seti ve "
    "çekim/sıkıştırma koşulları için geçerlidir; genelleme ayrıca test edilmelidir."
)


def eer_hesapla(fpr, tpr, esikler):
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(esikler[i])


def _guven_ozeti(degerler: list[float], toplam: int) -> dict[str, float | int]:
    d = np.asarray(degerler, dtype=np.float64)
    olculen = int(np.sum(d > 0.0))
    sifir_orani = float(1.0 - (olculen / max(1, toplam)))
    pozitif = d[d > 0.0]
    if pozitif.size == 0:
        return {
            "olculen_adet": 0,
            "toplam_adet": toplam,
            "sifir_guven_orani": round(sifir_orani, 4),
            "ortalama": 0.0,
            "medyan": 0.0,
            "p10": 0.0,
            "p90": 0.0,
        }
    return {
        "olculen_adet": olculen,
        "toplam_adet": toplam,
        "sifir_guven_orani": round(sifir_orani, 4),
        "ortalama": round(float(pozitif.mean()), 4),
        "medyan": round(float(np.median(pozitif)), 4),
        "p10": round(float(np.percentile(pozitif, 10)), 4),
        "p90": round(float(np.percentile(pozitif, 90)), 4),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deepfake süzgeci değerlendirmesi")
    ap.add_argument("--set", default="data/eval_deepfake", help="veri seti kök dizini")
    ap.add_argument("--csv", dest="csv_yolu", default=None, help="CSV manifest yolu")
    ap.add_argument("--format", default="auto", choices=list(DESTEKLENEN_FORMATLAR))
    ap.add_argument("--gercek-dizin", "--real-dir", dest="gercek_dizin", default=None)
    ap.add_argument("--sahte-dizin", "--fake-dir", dest="sahte_dizin", default=None)
    ap.add_argument("--veri-kaynagi", default="otomatik", choices=["otomatik", "sentetik", "gercek"])
    ap.add_argument("--veri-adi", default="")
    ap.add_argument("--profil", default=None, help="sürümlü kalibrasyon profili (thresholds.json)")
    ap.add_argument("--cikti", default="data/rapor_deepfake")
    ap.add_argument("--esik", type=float, default=None, help="karar eşiği (varsayılan: profil/esik_supheli)")
    ap.add_argument("--max-kare", type=int, default=30)
    ap.add_argument("--max-ornek", type=int, default=None)
    ap.add_argument("--grafiksiz", action="store_true", help="PNG grafik üretimini atla")
    a = ap.parse_args(argv)

    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

    cikti = os.path.abspath(a.cikti)
    os.makedirs(cikti, exist_ok=True)

    kume = veri_kumesi_yukle(
        set_yolu=None if (a.csv_yolu or a.gercek_dizin or a.sahte_dizin) else a.set,
        csv_yolu=a.csv_yolu,
        gercek_dizin=a.gercek_dizin,
        sahte_dizin=a.sahte_dizin,
        format=a.format,
        veri_kaynagi=a.veri_kaynagi,
        veri_seti=a.veri_adi,
        max_ornek=a.max_ornek,
    )
    if not kume.ornekler:
        print("HATA: değerlendirilecek örnek bulunamadı.")
        return 1

    suzgec = DeepfakeSuzgeci(profil=a.profil)
    karar_esigi = float(a.esik) if a.esik is not None else float(suzgec.esik_supheli)
    uyari = UYARI_SENTETIK if kume.veri_kaynagi == "sentetik" else UYARI_GERCEK

    y_true: list[int] = []
    risk_skoru: list[float] = []
    alt_turler: list[str] = []
    kanal_skor: dict[str, list[tuple[int, float]]] = {}
    kanal_guven: dict[str, list[float]] = {}
    katman_skor: dict[str, list[tuple[int, float]]] = {}
    katman_guven: dict[str, list[float]] = {}
    katman_takildi: dict[str, dict[str, list[int]]] = {}

    toplam = len(kume.ornekler)
    print(f"VERİ KAYNAĞI: {kume.veri_kaynagi.upper()} ({kume.veri_seti}, format={kume.format})")
    print(f"{toplam} örnek değerlendiriliyor...")
    for i, o in enumerate(kume.ornekler):
        rapor = suzgec.dosya(o.yol, max_kare=a.max_kare)
        y_true.append(o.etiket)
        risk_skoru.append(rapor.risk)
        alt_turler.append(o.alt_tur)
        for c in rapor.pad.channels:
            kanal_guven.setdefault(c.name, []).append(0.0 if c.error else float(c.confidence))
            if c.error or c.confidence <= 0:
                continue
            kanal_skor.setdefault(c.name, []).append((i, c.attack_score * c.confidence))
        for k in rapor.katmanlar:
            katman_guven.setdefault(k.ad, []).append(float(k.guven) if k.olculdu else 0.0)
            if not k.olculdu:
                continue
            katman_skor.setdefault(k.ad, []).append((i, k.skor))
            kayit = katman_takildi.setdefault(k.ad, {})
            kayit.setdefault(o.alt_tur, []).append(1 if k.takildi else 0)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{toplam}")

    y_true_d = np.array(y_true)
    risk = np.array(risk_skoru)
    alt_dizi = np.array(alt_turler)
    saldiri_m = y_true_d == 1
    gercek_m = y_true_d == 0

    if len(set(y_true)) > 1:
        auc = float(roc_auc_score(y_true_d, risk))
        fpr, tpr, esikler = roc_curve(y_true_d, risk)
        eer, eer_esik = eer_hesapla(fpr, tpr, esikler)
    else:
        auc, eer, eer_esik = float("nan"), float("nan"), float("nan")
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])

    tahmin = (risk >= karar_esigi).astype(int)
    apcer = float(np.mean(tahmin[saldiri_m] == 0)) if saldiri_m.any() else float("nan")
    bpcer = float(np.mean(tahmin[gercek_m] == 1)) if gercek_m.any() else float("nan")
    acer = (apcer + bpcer) / 2.0 if np.isfinite(apcer) and np.isfinite(bpcer) else float("nan")
    cm = confusion_matrix(y_true_d, tahmin, labels=[0, 1]).tolist()

    def _auc_tablosu(kaynak: dict[str, list[tuple[int, float]]]) -> dict[str, float]:
        cikti_: dict[str, float] = {}
        for ad, ciftler in kaynak.items():
            idx = np.array([i for i, _ in ciftler])
            sk = np.array([v for _, v in ciftler])
            yt = y_true_d[idx]
            if len(set(yt.tolist())) > 1:
                cikti_[ad] = float(roc_auc_score(yt, sk))
        return dict(sorted(cikti_.items(), key=lambda kv: kv[1], reverse=True))

    kanal_auc = _auc_tablosu(kanal_skor)
    katman_auc = _auc_tablosu(katman_skor)
    kanal_guven_dagilimi = {ad: _guven_ozeti(v, toplam) for ad, v in sorted(kanal_guven.items())}
    katman_guven_dagilimi = {}
    for ad, v in sorted(katman_guven.items()):
        oz = _guven_ozeti(v, toplam)
        oz["olculemeyen_oran"] = oz.pop("sifir_guven_orani")
        katman_guven_dagilimi[ad] = oz

    gercek_alt_turler = {alt_turler[i] for i in range(toplam) if y_true[i] == 0}
    aileler = sorted({alt_turler[i] for i in range(toplam) if y_true[i] == 1 and alt_turler[i]})
    aile_katman: dict[str, dict[str, float]] = {}
    for aile in aileler:
        pay: dict[str, float] = {}
        for katman_ad, kayit in katman_takildi.items():
            deger = kayit.get(aile, [])
            if deger:
                pay[katman_ad] = float(np.mean(deger))
        aile_katman[aile] = dict(sorted(pay.items(), key=lambda kv: kv[1], reverse=True))

    gercek_yanlis: dict[str, float] = {}
    for katman_ad, kayit in katman_takildi.items():
        birlesik: list[int] = []
        for g_alt in gercek_alt_turler:
            birlesik.extend(kayit.get(g_alt, []))
        if birlesik:
            gercek_yanlis[katman_ad] = float(np.mean(birlesik))

    aile_risk = {
        aile: float(risk[alt_dizi == aile].mean())
        for aile in sorted({t for t in alt_turler if t})
        if np.any(alt_dizi == aile)
    }

    metrikler = {
        "veri_kaynagi": kume.veri_kaynagi,
        "veri_seti": kume.veri_seti,
        "format": kume.format,
        "kalibrasyon_profili": str(a.profil) if a.profil else None,
        "uyari": uyari,
        "ornek_sayisi": toplam,
        "gercek": int(gercek_m.sum()),
        "sahte": int(saldiri_m.sum()),
        "auc": auc if np.isfinite(auc) else None,
        "eer": eer if np.isfinite(eer) else None,
        "eer_esik": eer_esik if np.isfinite(eer_esik) else None,
        "karar_esigi": karar_esigi,
        "apcer_kacan_sahte": apcer if np.isfinite(apcer) else None,
        "bpcer_reddedilen_gercek": bpcer if np.isfinite(bpcer) else None,
        "acer": acer if np.isfinite(acer) else None,
        "karisiklik_matrisi": {"satir=gercek_dogru": ["gercek", "sahte"], "matris": cm},
        "kanal_auc": kanal_auc,
        "katman_auc": katman_auc,
        "kanal_guven_dagilimi": kanal_guven_dagilimi,
        "katman_guven_dagilimi": katman_guven_dagilimi,
        "aile_bazli_katman_yakalama_orani": aile_katman,
        "gercekte_katman_yanlis_takilma_orani": gercek_yanlis,
        "alt_tur_ortalama_risk": aile_risk,
        "gercek_risk_ort": float(risk[gercek_m].mean()) if gercek_m.any() else None,
        "sahte_risk_ort": float(risk[saldiri_m].mean()) if saldiri_m.any() else None,
    }
    with open(os.path.join(cikti, "metrikler.json"), "w", encoding="utf-8") as f:
        json.dump(metrikler, f, ensure_ascii=False, indent=2)

    if not a.grafiksiz and np.isfinite(auc):
        fig, ax = plt.subplots(figsize=(6.4, 6), facecolor=KAGIT)
        ax.set_facecolor(KAGIT)
        ax.plot(fpr, tpr, color=BAKIR, lw=2.4, label=f"ROC (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color=PATINA, lw=1, label="rastgele")
        ax.scatter([eer], [1 - eer], color=MUREKKEP, zorder=5, label=f"EER={eer * 100:.1f}%")
        ax.set_xlabel("gerçek içeriğin yanlışlıkla sahte sayılması", color=MUREKKEP)
        ax.set_ylabel("yakalanan sahte oranı", color=MUREKKEP)
        ax.set_title(
            f"Deepfake matematiksel süzgeci — ROC [{kume.veri_kaynagi.upper()}]", color=MUREKKEP
        )
        ax.legend(facecolor=KAGIT, edgecolor=PATINA, labelcolor=MUREKKEP)
        ax.grid(True, color="#C8D2D0", lw=0.6)
        ax.tick_params(colors=MUREKKEP)
        for k in ax.spines.values():
            k.set_color("#C8D2D0")
        fig.text(0.5, 0.005, uyari, ha="center", fontsize=6.0, color=PATINA, wrap=True)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(os.path.join(cikti, "roc.png"), dpi=150, facecolor=KAGIT)
        plt.close(fig)

        if aile_katman:
            katman_adlari = [k.ad for k in KATMANLAR if k.ad in katman_takildi]
            matris = np.array(
                [
                    [aile_katman.get(aile, {}).get(kad, np.nan) for kad in katman_adlari]
                    for aile in aileler
                ],
                dtype=float,
            )
            fig2, ax2 = plt.subplots(
                figsize=(1.6 + 1.25 * len(katman_adlari), 1.6 + 0.6 * len(aileler)),
                facecolor=KAGIT,
            )
            gorsel = ax2.imshow(matris, cmap="copper_r", vmin=0.0, vmax=1.0, aspect="auto")
            ax2.set_xticks(range(len(katman_adlari)), katman_adlari, color=MUREKKEP)
            ax2.set_yticks(range(len(aileler)), aileler, color=MUREKKEP)
            for r in range(matris.shape[0]):
                for c in range(matris.shape[1]):
                    v = matris[r, c]
                    if np.isfinite(v):
                        ax2.text(
                            c, r, f"{v:.2f}", ha="center", va="center",
                            color=KAGIT if v > 0.5 else MUREKKEP, fontsize=9,
                        )
            ax2.set_title(
                f"Katman x üretim ailesi [{kume.veri_kaynagi.upper()}]\n"
                "(takılma oranı; 1.00 = ailenin tamamı)",
                color=MUREKKEP,
                fontsize=10,
            )
            fig2.colorbar(gorsel, ax=ax2, fraction=0.03)
            fig2.text(0.5, 0.005, uyari, ha="center", fontsize=6.0, color=PATINA, wrap=True)
            fig2.tight_layout(rect=(0, 0.05, 1, 1))
            fig2.savefig(os.path.join(cikti, "katman_aile.png"), dpi=150, facecolor=KAGIT)
            plt.close(fig2)

    print("\n" + "=" * 68)
    print(
        f"  DEEPFAKE SÜZGECİ [{kume.veri_kaynagi.upper()}]  ({toplam} örnek: "
        f"{int(gercek_m.sum())} gerçek + {int(saldiri_m.sum())} sahte)"
    )
    print("=" * 68)
    print(f"  AUC ......................... {auc:.3f}")
    print(f"  EER ......................... {eer * 100:.1f}%  (eşik risk={eer_esik:.1f})")
    print(f"  Karar eşiği ................. risk >= {karar_esigi:.1f}")
    print(f"  APCER (kaçan sahte) ......... {apcer * 100:.1f}%")
    print(f"  BPCER (reddedilen gerçek) ... {bpcer * 100:.1f}%")
    print(f"  ACER ........................ {acer * 100:.1f}%")
    print("\n  Kanal güven dağılımı (medyan / p10..p90 / güven=0):")
    for ad, oz in kanal_guven_dagilimi.items():
        print(
            f"    {ad:16s} med={oz['medyan']:.2f}  "
            f"({oz['p10']:.2f}..{oz['p90']:.2f})  sıfır={oz['sifir_guven_orani'] * 100:.0f}%"
        )
    print("\n  " + uyari)
    print(f"\n  Rapor: {cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
