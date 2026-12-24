"""
PAD değerlendirmesi — ROC/AUC, EER ve ISO/IEC 30107-3 metrikleri.

ISO/IEC 30107-3 sunum saldırısı tespiti metrikleri:
  APCER (Attack Presentation Classification Error Rate): kaçırılan saldırılar.
  BPCER (Bona Fide Presentation Classification Error Rate): reddedilen gerçekler.
  ACER  (Average Classification Error Rate): (APCER + BPCER) / 2.

Metrik dürüstlüğü: veri kaynağı (`sentetik` vs `gercek`) her zaman açıkça
raporlanır; sentetik sonuçlar saha doğruluğu gibi sunulmaz.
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

from pad.engine import PadEngine  # noqa: E402
from tools.datasets import DESTEKLENEN_FORMATLAR, veri_kumesi_yukle  # noqa: E402

MUREKKEP = "#0F1E22"
BAKIR = "#A5522A"
PATINA = "#2F6F68"
KAGIT = "#EDF0EE"
UYARI_SENTETIK = (
    "SENTETİK değerlendirme seti — gerçek saldırı verisinde başarım farklı olur. "
    "Bu sayılar ayırt etme yeteneğinin göstergesidir, saha doğruluğu değildir."
)
UYARI_GERCEK = (
    "GERÇEK veri seti değerlendirmesi — sonuçlar yalnızca bu veri seti ve "
    "çekim koşulları için geçerlidir."
)


def eer_hesapla(fpr, tpr, esikler):
    """FPR ile FNR'nin kesiştiği nokta = Equal Error Rate."""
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


def main(argv=None):
    ap = argparse.ArgumentParser(description="PAD değerlendirmesi")
    ap.add_argument("--set", default="data/eval", help="değerlendirme seti dizini")
    ap.add_argument("--csv", dest="csv_yolu", default=None, help="CSV manifest yolu")
    ap.add_argument("--format", default="auto", choices=list(DESTEKLENEN_FORMATLAR))
    ap.add_argument("--veri-kaynagi", default="otomatik", choices=["otomatik", "sentetik", "gercek"])
    ap.add_argument("--veri-adi", default="")
    ap.add_argument("--profil", default=None, help="sürümlü kalibrasyon profili (thresholds.json)")
    ap.add_argument("--cikti", default="data/rapor", help="rapor çıktı dizini")
    ap.add_argument(
        "--esik",
        type=float,
        default=None,
        help="karar eşiği (varsayılan: profil/esik_supheli)",
    )
    ap.add_argument("--max-ornek", type=int, default=None)
    ap.add_argument("--grafiksiz", action="store_true")
    a = ap.parse_args(argv)

    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

    cikti = os.path.abspath(a.cikti)
    os.makedirs(cikti, exist_ok=True)

    kume = veri_kumesi_yukle(
        set_yolu=None if a.csv_yolu else a.set,
        csv_yolu=a.csv_yolu,
        format=a.format,
        veri_kaynagi=a.veri_kaynagi,
        veri_seti=a.veri_adi,
        max_ornek=a.max_ornek,
    )
    if not kume.ornekler:
        print("HATA: etiket bulunamadı. Önce make_dataset.py çalıştırın.")
        return 1

    motor = PadEngine(profil=a.profil)
    karar_esigi = float(a.esik) if a.esik is not None else float(motor.esik_supheli)
    uyari = UYARI_SENTETIK if kume.veri_kaynagi == "sentetik" else UYARI_GERCEK

    y_true, risk_skoru, alt_turler = [], [], []
    kanal_skor: dict[str, list[tuple[int, float]]] = {}
    kanal_guven: dict[str, list[float]] = {}
    toplam = len(kume.ornekler)
    print(f"VERİ KAYNAĞI: {kume.veri_kaynagi.upper()} ({kume.veri_seti}, format={kume.format})")
    print(f"{toplam} görüntü değerlendiriliyor...")
    for i, o in enumerate(kume.ornekler):
        rapor = motor.analiz_et_dosya(o.yol)
        y_true.append(o.etiket)
        risk_skoru.append(rapor.risk_score)
        alt_turler.append(o.alt_tur)
        for c in rapor.channels:
            kanal_guven.setdefault(c.name, []).append(0.0 if c.error else float(c.confidence))
            if c.error or c.confidence <= 0:
                continue
            kanal_skor.setdefault(c.name, []).append((i, c.attack_score * c.confidence))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{toplam}")
    alt_turler = np.array(alt_turler)

    y_true = np.array(y_true)
    risk = np.array(risk_skoru)

    if len(set(y_true)) > 1:
        auc = float(roc_auc_score(y_true, risk))
        fpr, tpr, esikler = roc_curve(y_true, risk)
        eer, eer_esik = eer_hesapla(fpr, tpr, esikler)
    else:
        auc, eer, eer_esik = float("nan"), float("nan"), float("nan")
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])

    tahmin = (risk >= karar_esigi).astype(int)
    saldiri_m = y_true == 1
    gercek_m = y_true == 0
    apcer = float(np.mean(tahmin[saldiri_m] == 0)) if saldiri_m.any() else float("nan")
    bpcer = float(np.mean(tahmin[gercek_m] == 1)) if gercek_m.any() else float("nan")
    acer = (apcer + bpcer) / 2.0 if np.isfinite(apcer) and np.isfinite(bpcer) else float("nan")
    cm = confusion_matrix(y_true, tahmin, labels=[0, 1]).tolist()

    kanal_auc = {}
    for ad, ciftler in kanal_skor.items():
        idx = np.array([i for i, _ in ciftler])
        sk = np.array([v for _, v in ciftler])
        yt = y_true[idx]
        if len(set(yt.tolist())) > 1:
            kanal_auc[ad] = float(roc_auc_score(yt, sk))
    kanal_auc = dict(sorted(kanal_auc.items(), key=lambda kv: kv[1], reverse=True))
    kanal_guven_dagilimi = {ad: _guven_ozeti(v, toplam) for ad, v in sorted(kanal_guven.items())}

    alt_tur_kanal_auc: dict[str, dict[str, float]] = {}
    gercek_idx = set(np.where(y_true == 0)[0].tolist())
    for alt in sorted({t for t in alt_turler if t and t != "gercek"}):
        hedef_idx = set(np.where(alt_turler == alt)[0].tolist()) | gercek_idx
        alt_auc = {}
        for ad, ciftler in kanal_skor.items():
            idx = np.array([i for i, _ in ciftler if i in hedef_idx])
            sk = np.array([v for _, v in ciftler if i in hedef_idx])
            if len(idx) == 0:
                continue
            yt = y_true[idx]
            if len(set(yt.tolist())) > 1:
                alt_auc[ad] = float(roc_auc_score(yt, sk))
        alt_tur_kanal_auc[alt] = dict(sorted(alt_auc.items(), key=lambda kv: kv[1], reverse=True))

    metrikler = {
        "veri_kaynagi": kume.veri_kaynagi,
        "veri_seti": kume.veri_seti,
        "format": kume.format,
        "kalibrasyon_profili": str(a.profil) if a.profil else None,
        "uyari": uyari,
        "ornek_sayisi": toplam,
        "gercek": int(gercek_m.sum()),
        "saldiri": int(saldiri_m.sum()),
        "auc": auc if np.isfinite(auc) else None,
        "eer": eer if np.isfinite(eer) else None,
        "eer_esik": eer_esik if np.isfinite(eer_esik) else None,
        "karar_esigi": karar_esigi,
        "apcer": apcer if np.isfinite(apcer) else None,
        "bpcer": bpcer if np.isfinite(bpcer) else None,
        "acer": acer if np.isfinite(acer) else None,
        "karisiklik_matrisi": {"satir=gercek_dogru": ["gercek", "saldiri"], "matris": cm},
        "kanal_auc": kanal_auc,
        "kanal_guven_dagilimi": kanal_guven_dagilimi,
        "alt_tur_kanal_auc": alt_tur_kanal_auc,
        "gercek_risk_ort": float(risk[gercek_m].mean()) if gercek_m.any() else None,
        "saldiri_risk_ort": float(risk[saldiri_m].mean()) if saldiri_m.any() else None,
    }
    with open(os.path.join(cikti, "metrikler.json"), "w", encoding="utf-8") as f:
        json.dump(metrikler, f, ensure_ascii=False, indent=2)

    if not a.grafiksiz and np.isfinite(auc):
        fig, ax = plt.subplots(figsize=(6.4, 6), facecolor=KAGIT)
        ax.set_facecolor(KAGIT)
        ax.plot(fpr, tpr, color=BAKIR, lw=2.4, label=f"ROC (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color=PATINA, lw=1, label="rastgele")
        ax.scatter([eer], [1 - eer], color=MUREKKEP, zorder=5, label=f"EER={eer * 100:.1f}%")
        ax.set_xlabel("BPCER (gerçek kullanıcının reddi)", color=MUREKKEP)
        ax.set_ylabel("1 − APCER (yakalanan saldırı oranı)", color=MUREKKEP)
        ax.set_title(f"PAD ROC eğrisi [{kume.veri_kaynagi.upper()}]", color=MUREKKEP)
        ax.legend(facecolor=KAGIT, edgecolor=PATINA, labelcolor=MUREKKEP)
        ax.grid(True, color="#C8D2D0", lw=0.6)
        ax.tick_params(colors=MUREKKEP)
        for k in ax.spines.values():
            k.set_color("#C8D2D0")
        fig.text(0.5, 0.005, uyari, ha="center", fontsize=6.2, color=PATINA, wrap=True)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(os.path.join(cikti, "roc.png"), dpi=150, facecolor=KAGIT)
        plt.close(fig)

        if kanal_auc:
            fig2, ax2 = plt.subplots(figsize=(7.2, 4.6), facecolor=KAGIT)
            ax2.set_facecolor(KAGIT)
            adlar = list(kanal_auc)
            degerler = [kanal_auc[k] for k in adlar]
            renkler = [BAKIR if v >= 0.7 else PATINA for v in degerler]
            ax2.barh(adlar[::-1], degerler[::-1], color=renkler[::-1])
            ax2.axvline(0.5, ls="--", color="#999", lw=1)
            ax2.set_xlim(0.3, 1.02)
            ax2.set_xlabel("kanal bazlı AUC (0.5 = ayırt edemiyor)", color=MUREKKEP)
            ax2.set_title(
                f"Hangi kanal ne kadar ayırıyor? [{kume.veri_kaynagi.upper()}]", color=MUREKKEP
            )
            ax2.tick_params(colors=MUREKKEP)
            for k in ax2.spines.values():
                k.set_color("#C8D2D0")
            fig2.text(0.5, 0.005, uyari, ha="center", fontsize=6.2, color=PATINA, wrap=True)
            fig2.tight_layout(rect=(0, 0.05, 1, 1))
            fig2.savefig(os.path.join(cikti, "kanal_auc.png"), dpi=150, facecolor=KAGIT)
            plt.close(fig2)

    print("\n" + "=" * 58)
    print(
        f"  PAD DEĞERLENDİRME [{kume.veri_kaynagi.upper()}]  ({toplam} örnek: "
        f"{int(gercek_m.sum())} gerçek + {int(saldiri_m.sum())} saldırı)"
    )
    print("=" * 58)
    print(f"  AUC ................ {auc:.3f}")
    print(f"  EER ................ {eer * 100:.1f}%  (eşik risk={eer_esik:.1f})")
    print(f"  Karar eşiği ........ risk >= {karar_esigi:.1f}")
    print(f"  APCER (kaçan saldırı) {apcer * 100:.1f}%")
    print(f"  BPCER (reddedilen gerçek) {bpcer * 100:.1f}%")
    print(f"  ACER ............... {acer * 100:.1f}%")
    print("\n  " + uyari)
    print(f"\n  Rapor: {cikti}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())
