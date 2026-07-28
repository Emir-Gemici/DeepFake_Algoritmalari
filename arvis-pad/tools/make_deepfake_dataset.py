"""
Deepfake süzgeci için sentetik değerlendirme seti üretici.

Neden ayrı bir set (data/eval varken)
-------------------------------------
`data/eval`, SUNUM SALDIRISI (PAD) için üretilmiştir: gerçek yüz ile ekran
replay / poster / düşük kaliteli JPEG'i ayırmayı ölçer. Deepfake süzgecini
orada değerlendirmek iki nedenle yanıltıcıdır:

  1. O setin "gerçek" görüntüleri `make_dataset.py` içinde SERT KENARLI bir
     yüz maskesiyle (`img[yuz_mask] = ...`) çizilir; yani teknik olarak birer
     kompozittirler. `harman_siniri` kanalı orada var olan gerçek bir dikişi
     görür ve haklı olarak ateşler — ama bu, deepfake başarımı hakkında
     yanlış bir tablo verir.
  2. O sette hiçbir örnek ÜRETİM izi (2x büyütme kafesi, bant sınırı, CFA
     yokluğu, kare kare yeniden üretim) taşımaz; süzgecin ölçtüğü şey orada
     yoktur.

Bu araç, süzgecin ölçtüğü izlerin FİZİKSEL MODELLERİNİ taşıyan bir set üretir.

Negatifler (gerçek)
-------------------
Çok ölçekli doku (1/f benzeri) + yumuşak geçişli yüz + sensör gürültüsü,
ardından **gerçek bir Bayer CFA örnekleme + demosaic zinciri** ve hafif JPEG.
Yani negatifler bir kameradan çıkmış gibi davranır: CFA izi taşır, güç yasasına
uyar, dikişi yoktur.

Pozitifler (sahte) — dört aile
------------------------------
  `yuz_degistirme`   : oval, tüylenmiş maskeyle harmanlanmış üretilmiş yüz
  `tam_kare_uretim`  : nearest / transposed-conv büyütme (spektral kopya bırakır)
  `difuzyon`         : bant sınırlı üretim (gürültü tabanı silinmiş, keskinleştirilmiş)
  `bolgesel_duzenleme`: kadrajın bir bölgesi ayrı kalitede yeniden kodlanmış

Video: `gercek` ve `deepfake` alt türleri (kare kare yeniden üretim).

DÜRÜSTLÜK UYARISI
-----------------
Bu örnekler gerçek bir üretici ağın çıktısı DEĞİLDİR. Üretici ağların
bıraktığı fiziksel izleri modelleyen vekillerdir. Buradan çıkan metrikler
algoritmanın AYIRT ETME YETENEĞİNİ gösterir; sahadaki doğruluğu göstermez.
Gerçek deepfake veri kümesi (FaceForensics++, Celeb-DF, DFDC gibi izinli
setler) elinize geçtiğinde `tools/kalibre_deepfake.py --dizin ... --sahte-dizin ...`
ile eşikler yeniden ölçülmeli, sonra bu değerlendirme tekrarlanmalıdır.

Kullanım
--------
    py -3 tools/make_deepfake_dataset.py --adet 32 --cikti data/eval_deepfake
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kalibre_deepfake import (  # noqa: E402
    _bbox_bul,
    buyutme,
    deepfake_video,
    difuzyon_benzeri,
    dokulu_taban,
    gercek_video,
    jpeg,
    kamera_benzeri,
    transposed_conv_benzeri,
    yuz_degistir,
)

SAHTE_AILELER = ("yuz_degistirme", "tam_kare_uretim", "difuzyon", "bolgesel_duzenleme")


def gercek_ornek(seed: int, rng: np.random.Generator) -> np.ndarray:
    """Kamera zincirinden geçmiş 'gerçek' örnek: CFA izi taşır, dikişi yoktur."""
    taban = dokulu_taban(seed)
    kamera = kamera_benzeri(taban)
    # Hafif, masum sıkıştırma. q92 üstü: CFA izi ölçülebilir kalsın ki
    # `sensor_izi` kanalı konuşabilsin (kapı eşiği için bkz. cfa.ESIK_IZ_VAR).
    return jpeg(kamera, int(rng.integers(93, 99)))


def bolgesel_duzenleme(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Kadrajın bir bölgesini ayrı ve daha sert kalitede yeniden kodlar."""
    out = jpeg(img, 94).copy()
    h, w = out.shape[:2]
    bh, bw = int(h * 0.30), int(w * 0.30)
    y0 = int(rng.integers(h // 6, h - bh - h // 6))
    x0 = int(rng.integers(w // 6, w - bw - w // 6))
    yama = jpeg(out[y0 : y0 + bh, x0 : x0 + bw], int(rng.integers(16, 30)))
    # geçişi hafif yumuşat: gerçek bir düzenleme aracı da öyle yapar
    maske = np.zeros((bh, bw), np.float32)
    cv2.rectangle(maske, (4, 4), (bw - 5, bh - 5), 1.0, -1)
    maske = cv2.GaussianBlur(maske, (0, 0), 4.0)[..., None]
    bolge = out[y0 : y0 + bh, x0 : x0 + bw].astype(np.float32)
    out[y0 : y0 + bh, x0 : x0 + bw] = np.clip(
        bolge * (1 - maske) + yama.astype(np.float32) * maske, 0, 255
    ).astype(np.uint8)
    return out


def sahte_ornek(aile: str, seed: int, rng: np.random.Generator) -> np.ndarray:
    """Belirtilen üretim ailesinden bir sahte örnek."""
    taban = dokulu_taban(seed)
    kamera = kamera_benzeri(taban)
    if aile == "yuz_degistirme":
        kaynak = dokulu_taban(seed + 500)
        img = yuz_degistir(kamera, kaynak, _bbox_bul(kamera), tuy=int(rng.integers(13, 27)))
    elif aile == "tam_kare_uretim":
        img = (
            transposed_conv_benzeri(kamera)
            if seed % 2 == 0
            else buyutme(kamera, 2, cv2.INTER_NEAREST)
        )
    elif aile == "difuzyon":
        img = difuzyon_benzeri(buyutme(kamera, 2, cv2.INTER_LINEAR))
    elif aile == "bolgesel_duzenleme":
        img = bolgesel_duzenleme(kamera, rng)
    else:
        raise ValueError(f"bilinmeyen aile: {aile}")
    # Sahteler de paylaşıma girerken sıkıştırılır — süzgeç bunu atlatabilmeli.
    return jpeg(img, int(rng.integers(85, 96)))


def video_yaz(yol: str, ctx, fps: float = 25.0) -> bool:
    """AnalysisContext karelerini mp4 olarak yazar."""
    h, w = ctx.frames[0].bgr.shape[:2]
    yazici = cv2.VideoWriter(yol, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not yazici.isOpened():
        return False
    try:
        for kare in ctx.frames:
            yazici.write(kare.bgr)
    finally:
        yazici.release()
    return os.path.exists(yol) and os.path.getsize(yol) > 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deepfake değerlendirme seti üretici")
    ap.add_argument("--adet", type=int, default=32, help="gerçek örnek sayısı (sahte de aynı)")
    ap.add_argument("--cikti", default="data/eval_deepfake")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--video-adet", type=int, default=3, help="her sınıftan video sayısı")
    a = ap.parse_args(argv)

    kok = os.path.abspath(a.cikti)
    os.makedirs(os.path.join(kok, "gercek"), exist_ok=True)
    os.makedirs(os.path.join(kok, "sahte"), exist_ok=True)
    os.makedirs(os.path.join(kok, "video"), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    satirlar: list[dict[str, str]] = []

    print(f"{a.adet} gerçek + {a.adet} sahte görüntü üretiliyor...")
    for i in range(a.adet):
        img = gercek_ornek(a.seed + i, rng)
        ad = f"gercek/g{i:03d}.png"
        cv2.imwrite(os.path.join(kok, ad), img)
        satirlar.append({"dosya": ad, "etiket": "gercek", "alt_tur": "gercek"})

    for i in range(a.adet):
        aile = SAHTE_AILELER[i % len(SAHTE_AILELER)]
        img = sahte_ornek(aile, a.seed + 1000 + i, rng)
        ad = f"sahte/s{i:03d}_{aile}.png"
        cv2.imwrite(os.path.join(kok, ad), img)
        satirlar.append({"dosya": ad, "etiket": "sahte", "alt_tur": aile})

    print(f"{a.video_adet} gerçek + {a.video_adet} sahte video üretiliyor...")
    video_sayisi = 0
    for i in range(a.video_adet):
        for etiket, uretici, alt in (
            ("gercek", gercek_video, "video_gercek"),
            ("sahte", deepfake_video, "video_deepfake"),
        ):
            ad = f"video/{alt}_{i:02d}.mp4"
            if video_yaz(os.path.join(kok, ad), uretici(n=30, seed=a.seed + 50 * i + 3)):
                satirlar.append({"dosya": ad, "etiket": etiket, "alt_tur": alt})
                video_sayisi += 1
    if video_sayisi == 0:
        print("  UYARI: video yazıcı (mp4v) açılamadı; set yalnızca görüntülerden oluşuyor.")

    with open(os.path.join(kok, "etiketler.csv"), "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=["dosya", "etiket", "alt_tur"])
        yazici.writeheader()
        yazici.writerows(satirlar)

    print(f"\nToplam {len(satirlar)} örnek yazıldı: {kok}")
    print("  " + ", ".join(f"{a_}={sum(1 for s in satirlar if s['alt_tur'] == a_)}"
                           for a_ in sorted({s['alt_tur'] for s in satirlar})))
    print("\n  DÜRÜSTLÜK: bu örnekler gerçek üretici ağ çıktısı değil, üretim")
    print("  izlerinin fiziksel modelleridir. Metrikler ayırt etme yeteneğini")
    print("  gösterir, saha doğruluğunu değil.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
