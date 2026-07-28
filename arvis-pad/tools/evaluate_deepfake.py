"""
Deepfake matematiksel süzgecinin değerlendirmesi — ROC/AUC, EER, ACER.

`tools/evaluate.py` ile aynı metrikleri hesaplar ama `DeepfakeSuzgeci`
üzerinden çalışır ve ek olarak **katman dökümü** raporlar: hangi süzgeç
katmanı hangi üretim ailesini yakalıyor. Süzgecin tasarım iddiası tam olarak
budur — hiçbir katman tek başına yeterli değildir, birlikte kapsarlar — ve bu
tablo o iddiayı sınar.

Kullanım
--------
    py -3 tools/make_deepfake_dataset.py --adet 32 --cikti data/eval_deepfake
    py -3 tools/evaluate_deepfake.py --set data/eval_deepfake --cikti data/rapor_deepfake

DÜRÜSTLÜK UYARISI: değerlendirme seti sentetiktir (bkz. make_deepfake_dataset.py).
Sayılar ayırt etme yeteneğinin göstergesidir, saha doğruluğu değildir.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pad.deepfake import ESIK_SUPHELI, KATMANLAR, DeepfakeSuzgeci  # noqa: E402

MUREKKEP = "#0F1E22"
BAKIR = "#A5522A"
PATINA = "#2F6F68"
KAGIT = "#EDF0EE"
UYARI = (
    "Sentetik degerlendirme seti — gercek deepfake verisinde basarim farkli olur. "
    "Bu sayilar ayirt etme yeteneginin gostergesidir, saha dogrulugu degildir."
)


def eer_hesapla(fpr, tpr, esikler):
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(esikler[i])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deepfake süzgeci değerlendirmesi")
    ap.add_argument("--set", default="data/eval_deepfake")
    ap.add_argument("--cikti", default="data/rapor_deepfake")
    ap.add_argument("--esik", type=float, default=ESIK_SUPHELI)
    ap.add_argument("--max-kare", type=int, default=30)
    a = ap.parse_args(argv)

    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

    set_kok = os.path.abspath(a.set)
    cikti = os.path.abspath(a.cikti)
    os.makedirs(cikti, exist_ok=True)

    etiket_yolu = os.path.join(set_kok, "etiketler.csv")
    if not os.path.exists(etiket_yolu):
        print(f"HATA: {etiket_yolu} yok. Önce make_deepfake_dataset.py çalıştırın.")
        return 1
    with open(etiket_yolu, encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    if not satirlar:
        print("HATA: etiket bulunamadı.")
        return 1

    suzgec = DeepfakeSuzgeci()
    y_true: list[int] = []
    risk_skoru: list[float] = []
    alt_turler: list[str] = []
    kanal_skor: dict[str, list[tuple[int, float]]] = {}
    katman_skor: dict[str, list[tuple[int, float]]] = {}
    katman_takildi: dict[str, dict[str, list[int]]] = {}

    print(f"{len(satirlar)} örnek değerlendiriliyor...")
    for i, s in enumerate(satirlar):
        yol = os.path.join(set_kok, s["dosya"])
        rapor = suzgec.dosya(yol, max_kare=a.max_kare)
        y_true.append(1 if s["etiket"] == "sahte" else 0)
        risk_skoru.append(rapor.risk)
        alt = s.get("alt_tur", "")
        alt_turler.append(alt)
        for c in rapor.pad.channels:
            if c.error or c.confidence <= 0:
                continue
            kanal_skor.setdefault(c.name, []).append((i, c.attack_score * c.confidence))
        for k in rapor.katmanlar:
            if not k.olculdu:
                continue
            katman_skor.setdefault(k.ad, []).append((i, k.skor))
            kayit = katman_takildi.setdefault(k.ad, {})
            kayit.setdefault(alt, []).append(1 if k.takildi else 0)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(satirlar)}")

    y_true_d = np.array(y_true)
    risk = np.array(risk_skoru)
    alt_dizi = np.array(alt_turler)
    saldiri_m = y_true_d == 1
    gercek_m = y_true_d == 0

    auc = float(roc_auc_score(y_true_d, risk)) if len(set(y_true)) > 1 else float("nan")
    fpr, tpr, esikler = roc_curve(y_true_d, risk)
    eer, eer_esik = eer_hesapla(fpr, tpr, esikler)

    tahmin = (risk >= a.esik).astype(int)
    apcer = float(np.mean(tahmin[saldiri_m] == 0)) if saldiri_m.any() else float("nan")
    bpcer = float(np.mean(tahmin[gercek_m] == 1)) if gercek_m.any() else float("nan")
    acer = (apcer + bpcer) / 2.0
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

    # Aile bazlı: her üretim ailesini hangi katman yakalıyor?
    aileler = sorted({t for t in alt_turler if t and t != "gercek"})
    aile_katman: dict[str, dict[str, float]] = {}
    for aile in aileler:
        pay: dict[str, float] = {}
        for katman_ad, kayit in katman_takildi.items():
            deger = kayit.get(aile, [])
            if deger:
                pay[katman_ad] = float(np.mean(deger))
        aile_katman[aile] = dict(sorted(pay.items(), key=lambda kv: kv[1], reverse=True))
    gercek_yanlis = {
        katman_ad: float(np.mean(kayit.get("gercek", []) + kayit.get("video_gercek", [])))
        for katman_ad, kayit in katman_takildi.items()
        if (kayit.get("gercek", []) + kayit.get("video_gercek", []))
    }

    aile_risk = {
        aile: float(risk[alt_dizi == aile].mean())
        for aile in sorted({t for t in alt_turler if t})
        if np.any(alt_dizi == aile)
    }

    metrikler = {
        "uyari": UYARI,
        "ornek_sayisi": len(y_true),
        "gercek": int(gercek_m.sum()),
        "sahte": int(saldiri_m.sum()),
        "auc": auc,
        "eer": eer,
        "eer_esik": eer_esik,
        "karar_esigi": a.esik,
        "apcer_kacan_sahte": apcer,
        "bpcer_reddedilen_gercek": bpcer,
        "acer": acer,
        "karisiklik_matrisi": {"satir=gercek_dogru": ["gercek", "sahte"], "matris": cm},
        "kanal_auc": kanal_auc,
        "katman_auc": katman_auc,
        "aile_bazli_katman_yakalama_orani": aile_katman,
        "gercekte_katman_yanlis_takilma_orani": gercek_yanlis,
        "alt_tur_ortalama_risk": aile_risk,
        "gercek_risk_ort": float(risk[gercek_m].mean()),
        "sahte_risk_ort": float(risk[saldiri_m].mean()),
    }
    with open(os.path.join(cikti, "metrikler.json"), "w", encoding="utf-8") as f:
        json.dump(metrikler, f, ensure_ascii=False, indent=2)

    # --- ROC ---
    fig, ax = plt.subplots(figsize=(6.4, 6), facecolor=KAGIT)
    ax.set_facecolor(KAGIT)
    ax.plot(fpr, tpr, color=BAKIR, lw=2.4, label=f"ROC (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=PATINA, lw=1, label="rastgele")
    ax.scatter([eer], [1 - eer], color=MUREKKEP, zorder=5, label=f"EER={eer * 100:.1f}%")
    ax.set_xlabel("gerçek içeriğin yanlışlıkla sahte sayılması", color=MUREKKEP)
    ax.set_ylabel("yakalanan sahte oranı", color=MUREKKEP)
    ax.set_title("Deepfake matematiksel süzgeci — ROC", color=MUREKKEP)
    ax.legend(facecolor=KAGIT, edgecolor=PATINA, labelcolor=MUREKKEP)
    ax.grid(True, color="#C8D2D0", lw=0.6)
    ax.tick_params(colors=MUREKKEP)
    for k in ax.spines.values():
        k.set_color("#C8D2D0")
    fig.text(0.5, 0.005, UYARI, ha="center", fontsize=6.2, color=PATINA, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(cikti, "roc.png"), dpi=150, facecolor=KAGIT)

    # --- katman x aile ısı tablosu ---
    if aile_katman:
        katman_adlari = [k.ad for k in KATMANLAR if k.ad in katman_takildi]
        matris = np.array(
            [[aile_katman.get(aile, {}).get(kad, np.nan) for kad in katman_adlari]
             for aile in aileler],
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
                    ax2.text(c, r, f"{v:.2f}", ha="center", va="center",
                             color=KAGIT if v > 0.5 else MUREKKEP, fontsize=9)
        ax2.set_title("Hangi katman hangi üretim ailesini yakalıyor?\n"
                      "(takılma oranı; 1.00 = ailenin tamamı)", color=MUREKKEP, fontsize=10)
        fig2.colorbar(gorsel, ax=ax2, fraction=0.03)
        fig2.text(0.5, 0.005, UYARI, ha="center", fontsize=6.2, color=PATINA, wrap=True)
        fig2.tight_layout(rect=(0, 0.05, 1, 1))
        fig2.savefig(os.path.join(cikti, "katman_aile.png"), dpi=150, facecolor=KAGIT)

    # --- terminal özeti ---
    print("\n" + "=" * 68)
    print(f"  DEEPFAKE SÜZGECİ DEĞERLENDİRME  ({len(y_true)} örnek: "
          f"{int(gercek_m.sum())} gerçek + {int(saldiri_m.sum())} sahte)")
    print("=" * 68)
    print(f"  AUC ......................... {auc:.3f}")
    print(f"  EER ......................... {eer * 100:.1f}%  (eşik risk={eer_esik:.1f})")
    print(f"  Karar eşiği ................. risk >= {a.esik:.0f}")
    print(f"  APCER (kaçan sahte) ......... {apcer * 100:.1f}%")
    print(f"  BPCER (reddedilen gerçek) ... {bpcer * 100:.1f}%")
    print(f"  ACER ........................ {acer * 100:.1f}%")
    print(f"  Gerçek/Sahte risk ortalaması: "
          f"{risk[gercek_m].mean():.1f} / {risk[saldiri_m].mean():.1f} "
          f"(ayrım {risk[saldiri_m].mean() - risk[gercek_m].mean():.1f} puan)")

    print("\n  Katman bazlı AUC:")
    for ad, v in katman_auc.items():
        cubuk = "█" * int(round(max(0.0, v - 0.5) * 40))
        print(f"    {ad:12s} {v:.3f}  {cubuk}")

    print("\n  Kanal bazlı AUC:")
    for ad, v in kanal_auc.items():
        cubuk = "█" * int(round(max(0.0, v - 0.5) * 40))
        print(f"    {ad:16s} {v:.3f}  {cubuk}")

    print("\n  Katman x üretim ailesi (takılma oranı) — süzgecin asıl iddiası:")
    katman_adlari = [k.ad for k in KATMANLAR if k.ad in katman_takildi]
    print("    " + " " * 20 + "".join(f"{k:>12s}" for k in katman_adlari))
    for aile in aileler:
        satir = "".join(
            f"{aile_katman.get(aile, {}).get(k, float('nan')):>12.2f}" for k in katman_adlari
        )
        print(f"    {aile:<20s}{satir}")
    if gercek_yanlis:
        satir = "".join(f"{gercek_yanlis.get(k, float('nan')):>12.2f}" for k in katman_adlari)
        print(f"    {'GERÇEK (yanlış)':<20s}{satir}")

    print("\n  Ortalama risk, alt türe göre:")
    for aile, v in sorted(aile_risk.items(), key=lambda kv: kv[1]):
        print(f"    {aile:<22s} {v:5.1f}")

    print("\n  " + UYARI)
    print(f"\n  Rapor: {cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
