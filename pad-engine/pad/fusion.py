"""
Karar füzyonu — kanal çıktılarını tek bir açıklanabilir karara dönüştürür.

Çıktı gereksinimleri:
  - saldırı türünün belirlenmesi
  - Gerçek/Canlı, Şüpheli veya Yüksek Risk sınıflandırması
  - 0–100 arasında genel sahtecilik risk skoru
  - kararın hangi bulgulara dayandığının açıklanması

Füzyon iki fikri birleştirir:
  1) Güvenle ağırlıklandırılmış ortalama — çok sayıda kanalın uzlaşması.
  2) "En güçlü kanıt" terimi — tek bir net fiziksel imza (ör. belirgin moiré
     tepesi) tek başına şüphe uyandırmak için yeterlidir. PAD literatüründe
     bir sunum saldırısının tespiti tipik olarak tek ayırt edici artefakta
     dayanır; bu yüzden nihai skora max_skor'un payını ekliyoruz.
"""

from __future__ import annotations

from .types import (
    KARAR_INCELE,
    KARAR_KABUL,
    KARAR_RED,
    SALDIRI_BASKI,
    SALDIRI_BELIRSIZ,
    SALDIRI_DEEPFAKE,
    SALDIRI_EKRAN_REPLAY,
    SALDIRI_YOK,
    SONUC_GERCEK,
    SONUC_SUPHELI,
    SONUC_YUKSEK_RISK,
    ChannelResult,
    PadReport,
)

# --- kanal ağırlıkları -----------------------------------------------------
# Fiziksel imza ne kadar zor taklit ediliyorsa ağırlığı o kadar yüksek.
# Moiré (ekran ızgarası) ve rPPG (canlılık) en güçlü ayırt edicilerdir.
#
# AİLE DENGESİ: kanallar iki aileye ayrılır.
#   fiziksel/canlılık : moire, rppg, ekran_kenari, zamansal, parlama, keskinlik  (toplam 7.2)
#   adli/artefakt     : doku, wavelet, residual, dct_jpeg, sikistirma            (toplam 4.6)
# Adli aile 5 kanala çıktığı için toplamı fiziksel aileyi bastırmasın diye
# sikistirma 0.8 -> 0.6'ya çekildi: ELA/8x8 ızgara ölçümlerinin bir kısmı artık
# dct_jpeg (kuantalama kafesi) ve residual (Gaussian artık) tarafından daha
# derin biçimde ölçülüyor, yani sikistirma kısmen tekrar bilgi taşıyor.
VARSAYILAN_AGIRLIKLAR: dict[str, float] = {
    "moire": 1.6,
    "rppg": 1.4,
    "doku": 1.3,
    "ekran_kenari": 1.2,
    "wavelet": 1.2,      # kart 5 — uzay-frekans lokalizasyonu (FFT'nin veremediği)
    "residual": 1.1,     # kart 6 — Gaussian yüksek geçiren artık istatistikleri
    "zamansal": 1.1,
    "parlama": 1.0,
    "dct_jpeg": 1.0,     # kart 4 — kuantalama kafesi ve bölgesel tutarsızlık
    "keskinlik": 0.9,
    "sikistirma": 0.6,
}

# Nihai skorda ağırlıklı ortalama ile en güçlü kanıtın payı.
AGIRLIKLI_PAYI = 0.75
MAX_KANIT_PAYI = 0.25

# --- karar eşikleri (0..100 risk) ------------------------------------------
ESIK_SUPHELI = 35.0  # altı: Gerçek/Kabul
ESIK_YUKSEK = 70.0  # üstü: Yüksek Risk/Ret
# Güven bu değerin altındaysa sistem tek başına RET veremez; belge düşük
# güvenli işlemleri insan incelemesine yönlendirmeyi şart koşar.
MIN_RET_GUVENI = 0.35

# Bir saldırı türünün "ilan edilebilmesi" için gereken en düşük oy kütlesi
# ve ikinci türle arasındaki en düşük fark (belirsizlik ayrımı).
SALDIRI_ESIK = 0.18
SALDIRI_AYRIM = 0.10


def _katki(r: ChannelResult, agirliklar: dict[str, float]) -> float:
    """Bir kanalın karara etki kütlesi: ağırlık × güven."""
    return float(agirliklar.get(r.name, 1.0)) * float(r.confidence)


def fuzyon(
    sonuclar: list[ChannelResult],
    agirliklar: dict[str, float] | None = None,
) -> tuple[float, float, dict[str, float]]:
    """
    Kanal sonuçlarını birleştirir.

    Dönüş: (risk_0_100, guven_0_1, katki_paylari)
    katki_paylari: her kanalın nihai skora yaptığı yüzde katkı (açıklama için).
    """
    agirliklar = agirliklar or VARSAYILAN_AGIRLIKLAR
    gecerli = [r for r in sonuclar if r.confidence > 0.0 and r.error is None]
    if not gecerli:
        return 0.0, 0.0, {}

    katkilar = {r.name: _katki(r, agirliklar) for r in gecerli}
    toplam_katki = sum(katkilar.values())
    if toplam_katki <= 0.0:
        return 0.0, 0.0, {}

    # 1) güvenle ağırlıklandırılmış ortalama saldırı skoru
    agirlikli = sum(katkilar[r.name] * r.attack_score for r in gecerli) / toplam_katki

    # 2) en güçlü tekil kanıt (yalnızca yeterince güvenilir kanallardan)
    guvenilir = [r for r in gecerli if r.confidence >= 0.4]
    max_skor = max((r.attack_score for r in guvenilir), default=agirlikli)

    nihai = AGIRLIKLI_PAYI * agirlikli + MAX_KANIT_PAYI * max_skor
    risk = float(min(100.0, max(0.0, nihai * 100.0)))

    # toplam güven: kanallar düştükçe (confidence=0) toplam güven de düşer
    toplam_agirlik = sum(float(agirliklar.get(r.name, 1.0)) for r in sonuclar) or 1.0
    guven = float(min(1.0, toplam_katki / toplam_agirlik))

    # açıklama için: her kanalın nihai skora katkı yüzdesi
    paylar: dict[str, float] = {}
    for r in gecerli:
        pay = (katkilar[r.name] * r.attack_score) / max(toplam_katki * agirlikli, 1e-9)
        paylar[r.name] = float(AGIRLIKLI_PAYI * pay * 100.0)
    return risk, guven, paylar


def saldiri_turu_belirle(
    sonuclar: list[ChannelResult],
    agirliklar: dict[str, float] | None = None,
) -> str:
    """attack_hint'leri kanal katkılarıyla oylayarak baskın saldırı türünü seçer."""
    agirliklar = agirliklar or VARSAYILAN_AGIRLIKLAR
    oylar: dict[str, float] = {}
    for r in sonuclar:
        if r.confidence <= 0.0 or r.error is not None or not r.attack_hint:
            continue
        # yalnızca saldırı lehine kanıt oy verir
        agirlik = _katki(r, agirliklar) * r.attack_score
        if agirlik <= 0:
            continue
        oylar[r.attack_hint] = oylar.get(r.attack_hint, 0.0) + agirlik

    if not oylar:
        return SALDIRI_YOK
    sirali = sorted(oylar.items(), key=lambda kv: kv[1], reverse=True)
    birinci_tur, birinci_oy = sirali[0]
    ikinci_oy = sirali[1][1] if len(sirali) > 1 else 0.0

    if birinci_oy < SALDIRI_ESIK:
        return SALDIRI_YOK
    if birinci_oy - ikinci_oy < SALDIRI_AYRIM:
        return SALDIRI_BELIRSIZ
    return birinci_tur


def karar_ver(
    risk_0_100: float,
    guven: float,
    *,
    esik_supheli: float = ESIK_SUPHELI,
    esik_yuksek: float = ESIK_YUKSEK,
    min_ret_guveni: float = MIN_RET_GUVENI,
) -> tuple[str, str]:
    """Risk skoru ve güvenden (sonuç sınıfı, karar) üretir."""
    if risk_0_100 < esik_supheli:
        return SONUC_GERCEK, KARAR_KABUL
    if risk_0_100 < esik_yuksek:
        return SONUC_SUPHELI, KARAR_INCELE
    # Yüksek risk: ancak güven yeterliyse otomatik RET; değilse insan incelemesi
    if guven < min_ret_guveni:
        return SONUC_YUKSEK_RISK, KARAR_INCELE
    return SONUC_YUKSEK_RISK, KARAR_RED


_SALDIRI_TR = {
    SALDIRI_YOK: "belirgin saldırı bulgusu yok",
    SALDIRI_EKRAN_REPLAY: "ekrandan video/foto yeniden oynatma (replay)",
    SALDIRI_BASKI: "basılı poster/fotoğraf saldırısı",
    SALDIRI_DEEPFAKE: "deepfake / GenAI ile üretilmiş içerik",
    SALDIRI_BELIRSIZ: "belirsiz — kanallar farklı saldırı türlerine işaret ediyor",
}


def aciklama_uret(
    sonuclar: list[ChannelResult],
    risk: float,
    saldiri_turu: str,
    paylar: dict[str, float] | None = None,
    *,
    esik_supheli: float = ESIK_SUPHELI,
    esik_yuksek: float = ESIK_YUKSEK,
) -> tuple[str, list[str]]:
    """Türkçe açıklama paragrafı ve katkıya göre sıralı kanıt cümleleri."""
    paylar = paylar or {}
    tur_metni = _SALDIRI_TR.get(saldiri_turu, saldiri_turu)

    if risk < esik_supheli:
        ana = (
            f"Analiz edilen görüntüde canlı ve gerçek bir sunuma dair bulgular baskın; "
            f"risk skoru {risk:.0f}/100. {tur_metni.capitalize()}."
        )
    elif risk < esik_yuksek:
        ana = (
            f"Görüntüde sunum saldırısına işaret eden bulgular var ancak kesin değil; "
            f"risk skoru {risk:.0f}/100 ile şüpheli bölgede. Öne çıkan bulgu: {tur_metni}. "
            f"İnsan incelemesi önerilir."
        )
    else:
        ana = (
            f"Görüntü yüksek olasılıkla bir sunum saldırısıdır; risk skoru {risk:.0f}/100. "
            f"Baskın saldırı türü: {tur_metni}."
        )

    # kanıtları katkıya göre sırala, en güçlü 5 kanalın ilk kanıtını al
    sirali = sorted(
        (r for r in sonuclar if r.confidence > 0 and r.error is None and r.evidence),
        key=lambda r: paylar.get(r.name, r.attack_score * r.confidence),
        reverse=True,
    )
    kanitlar: list[str] = []
    for r in sirali[:5]:
        pay = paylar.get(r.name)
        etiket = f"{r.name} kanalı"
        if pay is not None:
            etiket += f" (katkı %{pay:.0f})"
        kanitlar.append(f"{etiket}: {r.evidence[0]}")
    return ana, kanitlar


def rapor_olustur(
    sonuclar: list[ChannelResult],
    kaynak: str,
    sure_ms: float,
    transaction_id: str | None = None,
    agirliklar: dict[str, float] | None = None,
    *,
    esik_supheli: float = ESIK_SUPHELI,
    esik_yuksek: float = ESIK_YUKSEK,
    min_ret_guveni: float = MIN_RET_GUVENI,
) -> PadReport:
    """Kanal sonuçlarından tam PadReport üretir."""
    risk, guven, paylar = fuzyon(sonuclar, agirliklar)
    saldiri = saldiri_turu_belirle(sonuclar, agirliklar)
    if risk < esik_supheli:
        # düşük riskte saldırı türü ilan etme
        saldiri = SALDIRI_YOK
    sonuc, karar = karar_ver(
        risk,
        guven,
        esik_supheli=esik_supheli,
        esik_yuksek=esik_yuksek,
        min_ret_guveni=min_ret_guveni,
    )
    aciklama, kanitlar = aciklama_uret(
        sonuclar,
        risk,
        saldiri,
        paylar,
        esik_supheli=esik_supheli,
        esik_yuksek=esik_yuksek,
    )

    hatalar = [f"{r.name}: {r.error}" for r in sonuclar if r.error]

    rapor = PadReport(
        risk_score=risk,
        result=sonuc,
        decision=karar,
        attack_type=saldiri,
        confidence=guven,
        explanation=aciklama,
        evidence=kanitlar,
        channels=list(sonuclar),
        kaynak=kaynak,
        elapsed_ms=sure_ms,
        errors=hatalar,
    )
    if transaction_id:
        rapor.transaction_id = transaction_id
    return rapor
