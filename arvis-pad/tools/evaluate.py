"""
PAD değerlendirmesi — ROC/AUC, EER ve ISO/IEC 30107-3 metrikleri.

ISO/IEC 30107-3 sunum saldırısı tespiti metrikleri (belge slayt 35'te bu standart
geçiyor):
  APCER (Attack Presentation Classification Error Rate): saldırı sunumlarının
        yanlışlıkla GERÇEK sayılma oranı — kaçırılan saldırılar. Düşük olmalı.
  BPCER (Bona Fide Presentation Classification Error Rate): gerçek sunumların
        yanlışlıkla SALDIRI sayılma oranı — rahatsız edilen gerçek kullanıcılar.
  ACER  (Average Classification Error Rate): (APCER + BPCER) / 2.

DÜRÜSTLÜK UYARISI: Değerlendirme seti sentetik saldırı simülasyonlarından oluşur;
gerçek saldırı verisinde başarım farklı olacaktır. Bu sayılar algoritmaların
ayırt etme yeteneğinin göstergesidir, sahada elde edilecek doğruluk değildir.

Kullanım:
    py -3 tools/make_dataset.py --adet 40 --cikti data/eval
    py -3 tools/evaluate.py --set data/eval --cikti data/rapor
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pad.engine import PadEngine  # noqa: E402
from pad.fusion import ESIK_SUPHELI  # noqa: E402

# moiré sunumuyla aynı palet
MUREKKEP = "#0F1E22"
BAKIR = "#A5522A"
PATINA = "#2F6F68"
KAGIT = "#EDF0EE"
UYARI = (
    "Sentetik degerlendirme seti — gercek saldiri verisinde basarim farkli olur. "
    "Bu sayilar ayirt etme yeteneginin gostergesidir, saha dogrulugu degildir."
)


def eer_hesapla(fpr, tpr, esikler):
    """FPR ile FNR'nin kesiştiği nokta = Equal Error Rate."""
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(esikler[i])


def main():
    ap = argparse.ArgumentParser(description="PAD değerlendirmesi")
    ap.add_argument("--set", default="data/eval", help="değerlendirme seti dizini")
    ap.add_argument("--cikti", default="data/rapor", help="rapor çıktı dizini")
    ap.add_argument("--esik", type=float, default=ESIK_SUPHELI,
                    help="karar eşiği (risk >= eşik -> saldırı)")
    a = ap.parse_args()

    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

    set_kok = os.path.abspath(a.set)
    cikti = os.path.abspath(a.cikti)
    os.makedirs(cikti, exist_ok=True)

    with open(os.path.join(set_kok, "etiketler.csv"), encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    if not satirlar:
        print("HATA: etiket bulunamadı. Önce make_dataset.py çalıştırın.")
        return 1

    motor = PadEngine()
    y_true, risk_skoru, alt_turler = [], [], []
    kanal_skor: dict[str, list[float]] = {}
    print(f"{len(satirlar)} görüntü değerlendiriliyor...")
    for i, s in enumerate(satirlar):
        yol = os.path.join(set_kok, s["dosya"])
        rapor = motor.analiz_et_dosya(yol)
        y_true.append(1 if s["etiket"] == "saldiri" else 0)
        risk_skoru.append(rapor.risk_score)
        alt_turler.append(s.get("alt_tur", ""))
        for c in rapor.channels:
            if c.error or c.confidence <= 0:
                continue
            kanal_skor.setdefault(c.name, []).append((i, c.attack_score * c.confidence))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(satirlar)}")
    alt_turler = np.array(alt_turler)

    y_true = np.array(y_true)
    risk = np.array(risk_skoru)

    auc = float(roc_auc_score(y_true, risk)) if len(set(y_true)) > 1 else float("nan")
    fpr, tpr, esikler = roc_curve(y_true, risk)
    eer, eer_esik = eer_hesapla(fpr, tpr, esikler)

    # ISO/IEC 30107-3, verilen karar eşiğinde
    tahmin = (risk >= a.esik).astype(int)
    saldiri_m = y_true == 1
    gercek_m = y_true == 0
    apcer = float(np.mean(tahmin[saldiri_m] == 0)) if saldiri_m.any() else float("nan")
    bpcer = float(np.mean(tahmin[gercek_m] == 1)) if gercek_m.any() else float("nan")
    acer = (apcer + bpcer) / 2.0
    cm = confusion_matrix(y_true, tahmin, labels=[0, 1]).tolist()

    # kanal bazlı AUC
    kanal_auc = {}
    for ad, ciftler in kanal_skor.items():
        idx = np.array([i for i, _ in ciftler])
        sk = np.array([v for _, v in ciftler])
        yt = y_true[idx]
        if len(set(yt.tolist())) > 1:
            kanal_auc[ad] = float(roc_auc_score(yt, sk))
    kanal_auc = dict(sorted(kanal_auc.items(), key=lambda kv: kv[1], reverse=True))

    # Uzman kanalların gerçek gücü ancak hedef saldırı türünde görünür.
    # Örn. moiré yalnızca ekran replay'de ateşlenir; tüm türlerde ortalaması
    # yanıltıcı biçimde düşük çıkar. Bu yüzden alt-tür bazlı AUC de hesaplanır.
    alt_tur_kanal_auc: dict[str, dict[str, float]] = {}
    gercek_idx = set(np.where(y_true == 0)[0].tolist())
    for alt in sorted(set(t for t in alt_turler if t and t != "gercek")):
        hedef_idx = set(np.where(alt_turler == alt)[0].tolist()) | gercek_idx
        alt_auc = {}
        for ad, ciftler in kanal_skor.items():
            idx = np.array([i for i, _ in ciftler if i in hedef_idx])
            sk = np.array([v for i, v in ciftler if i in hedef_idx])
            if len(idx) == 0:
                continue
            yt = y_true[idx]
            if len(set(yt.tolist())) > 1:
                alt_auc[ad] = float(roc_auc_score(yt, sk))
        alt_tur_kanal_auc[alt] = dict(sorted(alt_auc.items(), key=lambda kv: kv[1], reverse=True))

    metrikler = {
        "uyari": UYARI,
        "ornek_sayisi": len(y_true),
        "gercek": int(gercek_m.sum()),
        "saldiri": int(saldiri_m.sum()),
        "auc": auc,
        "eer": eer,
        "eer_esik": eer_esik,
        "karar_esigi": a.esik,
        "apcer": apcer,
        "bpcer": bpcer,
        "acer": acer,
        "karisiklik_matrisi": {"satir=gercek_dogru": ["gercek", "saldiri"], "matris": cm},
        "kanal_auc": kanal_auc,
        "alt_tur_kanal_auc": alt_tur_kanal_auc,
        "gercek_risk_ort": float(risk[gercek_m].mean()),
        "saldiri_risk_ort": float(risk[saldiri_m].mean()),
    }
    with open(os.path.join(cikti, "metrikler.json"), "w", encoding="utf-8") as f:
        json.dump(metrikler, f, ensure_ascii=False, indent=2)

    # --- ROC grafiği ---
    fig, ax = plt.subplots(figsize=(6.4, 6), facecolor=KAGIT)
    ax.set_facecolor(KAGIT)
    ax.plot(fpr, tpr, color=BAKIR, lw=2.4, label=f"ROC (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=PATINA, lw=1, label="rastgele")
    ax.scatter([eer], [1 - eer], color=MUREKKEP, zorder=5, label=f"EER={eer*100:.1f}%")
    ax.set_xlabel("BPCER (gerçek kullanıcının reddi)", color=MUREKKEP)
    ax.set_ylabel("1 − APCER (yakalanan saldırı oranı)", color=MUREKKEP)
    ax.set_title("PAD ROC eğrisi", color=MUREKKEP)
    ax.legend(facecolor=KAGIT, edgecolor=PATINA, labelcolor=MUREKKEP)
    ax.grid(True, color="#C8D2D0", lw=0.6)
    ax.tick_params(colors=MUREKKEP)
    for k in ax.spines.values():
        k.set_color("#C8D2D0")
    fig.text(0.5, 0.005, UYARI, ha="center", fontsize=6.2, color=PATINA, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(cikti, "roc.png"), dpi=150, facecolor=KAGIT)

    # --- kanal AUC grafiği ---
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
        ax2.set_title("Hangi kanal ne kadar ayırıyor?", color=MUREKKEP)
        ax2.tick_params(colors=MUREKKEP)
        for k in ax2.spines.values():
            k.set_color("#C8D2D0")
        fig2.text(0.5, 0.005, UYARI, ha="center", fontsize=6.2, color=PATINA, wrap=True)
        fig2.tight_layout(rect=(0, 0.05, 1, 1))
        fig2.savefig(os.path.join(cikti, "kanal_auc.png"), dpi=150, facecolor=KAGIT)

    # --- terminal özeti ---
    print("\n" + "=" * 58)
    print(f"  PAD DEĞERLENDİRME  ({len(y_true)} örnek: "
          f"{int(gercek_m.sum())} gerçek + {int(saldiri_m.sum())} saldırı)")
    print("=" * 58)
    print(f"  AUC ................ {auc:.3f}")
    print(f"  EER ................ {eer*100:.1f}%  (eşik risk={eer_esik:.1f})")
    print(f"  Karar eşiği ........ risk >= {a.esik:.0f}")
    print(f"  APCER (kaçan saldırı) {apcer*100:.1f}%")
    print(f"  BPCER (reddedilen gerçek) {bpcer*100:.1f}%")
    print(f"  ACER ............... {acer*100:.1f}%")
    print(f"  Gerçek/Saldırı risk ort: {risk[gercek_m].mean():.1f} / {risk[saldiri_m].mean():.1f}")
    print("\n  Kanal bazlı AUC (tüm saldırı türleri karışık):")
    for ad, v in kanal_auc.items():
        cubuk = "█" * int(round((v - 0.5) * 40)) if v > 0.5 else ""
        print(f"    {ad:14s} {v:.3f}  {cubuk}")
    print("\n  Saldırı türüne göre en güçlü 3 kanal (uzman kanallar burada parlar):")
    for alt, ka in alt_tur_kanal_auc.items():
        ilk3 = list(ka.items())[:3]
        metin = ", ".join(f"{ad}={v:.2f}" for ad, v in ilk3)
        print(f"    {alt:18s} -> {metin}")
    print("\n  " + UYARI)
    print(f"\n  Rapor: {cikti}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())
