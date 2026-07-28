"""
Sentetik PAD değerlendirme seti üretici.

Gerçek yüz/saldırı veri seti elimizde olmadığı için, saldırıların FİZİKSEL
imzalarını modelleyen prosedürel bir set üretiyoruz. Her "gerçek" görüntüden
üç saldırı çeşidi türetilir; içerik paylaşıldığı için fark, yalnızca saldırının
eklediği fiziksel artefakttan kaynaklanır (adil karşılaştırma).

Saldırı çeşitleri ve fiziksel gerekçeleri:
  ekran_replay   : LCD subpiksel ızgarası (çarpımsal RGB şeritleri) + hafif dönme
                   + downsample/upsample ile moiré + ekran parlaması + daralmış
                   dinamik aralık + cihaz çerçevesi. -> moiré, parlama, ekran_kenari.
  poster_baski   : optik bulanıklık (yüksek frekans kaybı) + doygunluk düşüşü
                   + kağıt dokusu (düşük frekans lekelenme) + matlaşma. -> doku, keskinlik.
  dusuk_kalite_jpeg : ikinci kez JPEG sıkıştırma (quality 30-50) -> 8x8 blok izi. -> sikistirma.

UYARI: Bu set sentetiktir. Buradan çıkan metrikler algoritmaların AYIRT ETME
yeteneğinin göstergesidir; sahadaki gerçek saldırı verisinde başarım farklı olur.

Kullanım:
    py -3 tools/make_dataset.py --adet 40 --cikti data/eval [--kaynak gercek_foto_klasoru]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

BOYUT = 512


def _coklu_oktav_gurultu(rng, h, w, oktavlar=(1, 2, 4, 8, 16), genlik=(27, 18, 10, 6, 3)):
    """Farklı ölçeklerde gürültü toplayarak gerçekçi cilt mikro-dokusu üretir.

    En ince oktav (1 px) LBP kod çeşitliliğini (doku entropisini) yükseltir;
    gerçek cildin ayırt edici özelliği budur.
    """
    birikim = np.zeros((h, w), np.float32)
    for olcek, g in zip(oktavlar, genlik):
        kaba = rng.normal(0, 1, (max(1, h // olcek), max(1, w // olcek))).astype(np.float32)
        buyuk = cv2.resize(kaba, (w, h), interpolation=cv2.INTER_LINEAR)
        birikim += g * buyuk
    return birikim


def gercek_yuz(seed: int) -> np.ndarray:
    """Prosedürel, mikro-dokulu 'gerçek' yüz görüntüsü (fotogerçekçi değil)."""
    rng = np.random.default_rng(seed)
    h = w = BOYUT
    ten = np.array([150 + rng.integers(-20, 20),
                    170 + rng.integers(-20, 20),
                    200 + rng.integers(-15, 15)], np.float32)  # BGR ten tonu

    img = np.full((h, w, 3), (60, 55, 50), np.float32)  # koyu arka plan

    # aydınlatma gradyanı (yandan ışık)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    isik = 0.75 + 0.5 * (1 - (xx / w))
    cx, cy = w // 2 + rng.integers(-15, 15), h // 2 + rng.integers(-10, 10)
    yuz_mask = (((xx - cx) / (w * 0.32)) ** 2 + ((yy - cy) / (h * 0.40)) ** 2) <= 1.0

    ten_kat = ten[None, None, :] * isik[..., None]
    img[yuz_mask] = ten_kat[yuz_mask]

    # cilt mikro-dokusu: çok oktavlı gürültü (doku entropisi için kritik)
    doku = _coklu_oktav_gurultu(rng, h, w)
    img[yuz_mask] += doku[yuz_mask][:, None]

    # gözenek benzeri ince benekler
    benek = (rng.random((h, w)) > 0.985).astype(np.float32)
    benek = cv2.GaussianBlur(benek, (0, 0), 0.6) * -35
    img[yuz_mask] += benek[yuz_mask][:, None]

    img = np.clip(img, 0, 255).astype(np.uint8)

    # yüz öğeleri
    gz = int(h * 0.04)
    cv2.circle(img, (cx - int(w * 0.12), cy - int(h * 0.08)), gz, (50, 45, 42), -1)
    cv2.circle(img, (cx + int(w * 0.12), cy - int(h * 0.08)), gz, (50, 45, 42), -1)
    cv2.circle(img, (cx - int(w * 0.12), cy - int(h * 0.08)), gz // 2, (230, 230, 235), -1)
    cv2.circle(img, (cx + int(w * 0.12), cy - int(h * 0.08)), gz // 2, (230, 230, 235), -1)
    cv2.ellipse(img, (cx, cy + int(h * 0.02)), (int(w * 0.03), int(h * 0.07)),
                0, 0, 360, (int(ten[0] * 0.8), int(ten[1] * 0.8), int(ten[2] * 0.85)), -1)
    cv2.ellipse(img, (cx, cy + int(h * 0.16)), (int(w * 0.09), int(h * 0.03)),
                0, 0, 180, (90, 70, 80), 4)
    cv2.ellipse(img, (cx - int(w * 0.12), cy - int(h * 0.14)),
                (int(w * 0.06), int(h * 0.02)), 0, 180, 360, (60, 55, 55), 5)
    cv2.ellipse(img, (cx + int(w * 0.12), cy - int(h * 0.14)),
                (int(w * 0.06), int(h * 0.02)), 0, 180, 360, (60, 55, 55), 5)

    # küçük, keskin cilt spekülaritesi (burun/alın)
    cv2.circle(img, (cx + int(w * 0.01), cy - int(h * 0.01)), 5, (245, 245, 248), -1)
    img = cv2.GaussianBlur(img, (0, 0), 0.4)  # yalnızca öğe kenarlarını yumuşat

    # fotoğraf grenleri — cilt mikro-dokusunu (1px) korumak için güçlü tutulur
    gren = rng.normal(0, 7, (h, w, 3))
    return np.clip(img.astype(np.float32) + gren, 0, 255).astype(np.uint8)


# --- saldırı dönüşümleri ---------------------------------------------------
def saldiri_ekran_replay(base: np.ndarray, rng) -> np.ndarray:
    h, w = base.shape[:2]
    img = base.astype(np.float32)

    # subpiksel RGB şerit ızgarası (LCD) — kanala göre kaydırmalı
    xx = np.arange(w)
    periyot = rng.uniform(2.6, 3.4)
    faz = 2 * np.pi * xx / periyot
    for k, kayma in enumerate((0.0, 2.094, 4.188)):  # B,G,R ~120° kaymalı
        img[:, :, k] *= (0.80 + 0.20 * (0.5 + 0.5 * np.sin(faz + kayma)))[None, :]

    # hafif dönme + downsample/upsample -> moiré vuruşu
    aci = rng.uniform(-2.5, 2.5)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    kucuk = cv2.resize(img, (int(w * 0.55), int(h * 0.55)), interpolation=cv2.INTER_LINEAR)
    img = cv2.resize(kucuk, (w, h), interpolation=cv2.INTER_LINEAR)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)

    # ekran parlaması: geniş, yumuşak, düşük doygunluklu leke
    ov = np.zeros((h, w), np.float32)
    px, py = rng.integers(w // 4, 3 * w // 4), rng.integers(h // 5, h // 2)
    cv2.circle(ov, (px, py), int(w * 0.18), 1.0, -1)
    ov = cv2.GaussianBlur(ov, (0, 0), 55)
    img += ov[..., None] * rng.uniform(55, 85)

    # daralmış dinamik aralık (ekranın kendi ışığı)
    img = 42 + img * rng.uniform(0.68, 0.78)
    # hafif mavi kayma
    img[:, :, 0] *= 1.06
    img = np.clip(img, 0, 255).astype(np.uint8)

    # cihaz çerçevesi
    m = rng.integers(8, 26)
    cv2.rectangle(img, (m, m), (w - m, h - m), (28, 28, 30), rng.integers(5, 9))
    return img


def saldiri_poster(base: np.ndarray, rng) -> np.ndarray:
    h, w = base.shape[:2]
    img = base.astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1.6, 2.4))  # yüksek frekans kaybı

    # doygunluk düşür
    hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= rng.uniform(0.55, 0.72)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # kağıt dokusu: düşük frekanslı lekelenme + hafif gren
    leke = _coklu_oktav_gurultu(rng, h, w, oktavlar=(16, 32, 64), genlik=(6, 5, 4))
    img += leke[..., None]
    img = 20 + img * 0.9  # matlaşma
    return np.clip(img, 0, 255).astype(np.uint8)


def saldiri_jpeg(base: np.ndarray, rng) -> np.ndarray:
    kalite = int(rng.integers(30, 50))
    ok, tampon = cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, kalite])
    return cv2.imdecode(tampon, cv2.IMREAD_COLOR) if ok else base


SALDIRILAR = {
    "ekran_replay": saldiri_ekran_replay,
    "poster_baski": saldiri_poster,
    "dusuk_kalite_jpeg": saldiri_jpeg,
}


def main():
    ap = argparse.ArgumentParser(description="Sentetik PAD değerlendirme seti üretici")
    ap.add_argument("--adet", type=int, default=40, help="üretilecek gerçek yüz sayısı")
    ap.add_argument("--cikti", default="data/eval", help="çıktı kök dizini")
    ap.add_argument("--kaynak", default=None, help="isteğe bağlı gerçek fotoğraf klasörü")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    kok = os.path.abspath(a.cikti)
    os.makedirs(os.path.join(kok, "gercek"), exist_ok=True)
    os.makedirs(os.path.join(kok, "saldiri"), exist_ok=True)

    kaynak_gorseller = []
    if a.kaynak and os.path.isdir(a.kaynak):
        for ad in sorted(os.listdir(a.kaynak)):
            if os.path.splitext(ad)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                kaynak_gorseller.append(os.path.join(a.kaynak, ad))

    satirlar = []
    rng = np.random.default_rng(a.seed)
    for i in range(a.adet):
        if kaynak_gorseller:
            g = cv2.imread(kaynak_gorseller[i % len(kaynak_gorseller)], cv2.IMREAD_COLOR)
            g = cv2.resize(g, (BOYUT, BOYUT))
        else:
            g = gercek_yuz(a.seed + i)

        gad = f"gercek/g{i:03d}.png"
        cv2.imwrite(os.path.join(kok, gad), g)
        satirlar.append((gad, "gercek", "gercek"))

        # her gerçekten bir saldırı çeşidi (döngüsel) — dengeli set
        alt = list(SALDIRILAR)[i % len(SALDIRILAR)]
        s = SALDIRILAR[alt](g, np.random.default_rng(a.seed + 1000 + i))
        sad = f"saldiri/s{i:03d}_{alt}.png"
        cv2.imwrite(os.path.join(kok, sad), s)
        satirlar.append((sad, "saldiri", alt))

    with open(os.path.join(kok, "etiketler.csv"), "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["dosya", "etiket", "alt_tur"])
        yaz.writerows(satirlar)

    print(f"Üretildi: {a.adet} gerçek + {a.adet} saldırı = {2 * a.adet} görüntü")
    print(f"Dizin: {kok}")
    print(f"Etiketler: {os.path.join(kok, 'etiketler.csv')}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
