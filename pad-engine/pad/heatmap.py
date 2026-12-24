"""
Isı haritası harmanlama ve sunum panosu üretimi.

Gereksinim: "tespit edilen manipülasyon bölgesinin mümkünse ısı
haritasıyla gösterilmesi" istiyor. Her kanal kendi uzamsal şüphe haritasını
üretir; burada bunlar karar katkılarıyla ağırlıklandırılıp tek bir ısı
haritasında birleştirilir ve sunum için okunaklı bir pano hazırlanır.
"""

from __future__ import annotations

import cv2
import numpy as np

from .fusion import VARSAYILAN_AGIRLIKLAR
from .types import (
    KARAR_INCELE,
    KARAR_KABUL,
    KARAR_RED,
    ChannelResult,
    PadReport,
)

# palet (BGR) — moiré sunumuyla aynı: mürekkep / bakır / patina / kağıt
RENK_MUREKKEP = (34, 30, 15)
RENK_BAKIR = (42, 82, 165)
RENK_KAGIT = (238, 240, 237)
RENK_PATINA = (104, 111, 47)


def harmanla(
    sonuclar: list[ChannelResult],
    sekil: tuple[int, int],
    agirliklar: dict[str, float] | None = None,
) -> np.ndarray:
    """
    Kanal ısı haritalarını katkılarıyla ağırlıklandırıp birleştirir.

    Karışım: ağırlıklı ortalama ile piksel-bazlı maksimumun ortası. Ortalama
    yaygın şüpheyi, maksimum ise tek bir kanalın güçlü lokalizasyonunu korur.
    """
    tablo = agirliklar if agirliklar is not None else VARSAYILAN_AGIRLIKLAR
    h, w = int(sekil[0]), int(sekil[1])
    toplam = np.zeros((h, w), np.float32)
    enbuyuk = np.zeros((h, w), np.float32)
    agirlik_top = 0.0
    for r in sonuclar:
        if r.heatmap is None or r.confidence <= 0.0 or r.error is not None:
            continue
        hm = r.heatmap.astype(np.float32)
        if hm.shape[:2] != (h, w):
            hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
        hm = np.clip(hm, 0.0, 1.0)
        katki = float(tablo.get(r.name, 1.0)) * r.confidence * r.attack_score
        if katki <= 0:
            continue
        toplam += katki * hm
        enbuyuk = np.maximum(enbuyuk, hm * min(1.0, katki))
        agirlik_top += katki
    if agirlik_top <= 0:
        return toplam
    ortalama = toplam / agirlik_top
    harman = 0.5 * ortalama + 0.5 * enbuyuk
    return np.clip(harman, 0.0, 1.0).astype(np.float32)


def kapla(bgr: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Isı haritasını görüntü üstüne renkli olarak bindirir (düşük ısı şeffaf)."""
    h, w = bgr.shape[:2]
    if heat.shape[:2] != (h, w):
        heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    heat = np.clip(heat, 0.0, 1.0)
    renkli = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    # piksel bazlı şeffaflık: ısı ne kadar yüksekse kaplama o kadar opak
    maske = (alpha * heat)[..., None]
    return (bgr.astype(np.float32) * (1 - maske) + renkli.astype(np.float32) * maske).astype(np.uint8)


_TR_ASCII = str.maketrans(
    {"ş": "s", "Ş": "S", "ı": "i", "İ": "I", "ğ": "g", "Ğ": "G",
     "ü": "u", "Ü": "U", "ö": "o", "Ö": "O", "ç": "c", "Ç": "C",
     "≈": "~", "°": "deg", "±": "+/-", "×": "x", "→": "->", "’": "'", "–": "-"}
)


def _ascii(metin: str) -> str:
    """cv2.putText Türkçe karakter basamaz; okunur ASCII'ye indirger."""
    return metin.translate(_TR_ASCII).encode("ascii", "replace").decode("ascii")


def _karar_rengi(karar: str) -> tuple[int, int, int]:
    if karar == KARAR_KABUL:
        return (90, 170, 90)      # yeşilimsi
    if karar == KARAR_INCELE:
        return (60, 170, 210)     # amber
    if karar == KARAR_RED:
        return (60, 60, 210)      # kırmızı
    return RENK_BAKIR


def rapor_gorseli(bgr: np.ndarray, heat: np.ndarray, rapor: PadReport) -> np.ndarray:
    """Sunum için tek kare pano: orijinal + ısı haritası + karar + kanıtlar."""
    yuk = 640
    kare_g = 560
    en = kare_g * 2 + 60
    pano = np.full((yuk, en, 3), RENK_MUREKKEP, np.uint8)

    def yerlestir(img, x0):
        h, w = img.shape[:2]
        olcek = min(kare_g / w, (yuk - 190) / h)
        yeni = cv2.resize(img, (int(w * olcek), int(h * olcek)))
        yh, yw = yeni.shape[:2]
        oy = 150 + (yuk - 190 - yh) // 2
        ox = x0 + (kare_g - yw) // 2
        pano[oy:oy + yh, ox:ox + yw] = yeni

    yerlestir(bgr, 20)
    yerlestir(kapla(bgr, heat, alpha=0.55), 40 + kare_g)

    # üst başlık şeridi
    renk = _karar_rengi(rapor.decision)
    cv2.rectangle(pano, (0, 0), (en, 120), (24, 22, 12), -1)
    cv2.rectangle(pano, (0, 116), (en, 124), renk, -1)
    cv2.putText(pano, _ascii("PAD Engine  |  Fraud Detection & Deepfake"),
                (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, RENK_KAGIT, 1, cv2.LINE_AA)
    baslik = _ascii(f"RISK {rapor.risk_score:.0f}/100   {rapor.result}   [{rapor.decision}]")
    cv2.putText(pano, baslik, (24, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, renk, 2, cv2.LINE_AA)
    cv2.putText(pano, _ascii(f"saldiri turu: {rapor.attack_type}   guven: {rapor.confidence:.2f}"),
                (en - 470, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RENK_KAGIT, 1, cv2.LINE_AA)

    # etiketler
    cv2.putText(pano, _ascii("orijinal"), (24, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.55, RENK_PATINA, 1, cv2.LINE_AA)
    cv2.putText(pano, _ascii("isi haritasi (supheli bolgeler)"), (60 + kare_g, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, RENK_BAKIR, 1, cv2.LINE_AA)

    # alt kanıt şeridi
    cv2.rectangle(pano, (0, yuk - 40), (en, yuk), (24, 22, 12), -1)
    kanit = rapor.evidence[0] if rapor.evidence else ""
    cv2.putText(pano, _ascii(kanit[:120]), (24, yuk - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, RENK_KAGIT, 1, cv2.LINE_AA)
    return pano
