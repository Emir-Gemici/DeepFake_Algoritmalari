"""
Deepfake matematiksel süzgeci — modelsiz, katmanlı eleme.

Ne yapar
--------
Bir fotoğrafı ya da videoyu **eğitilmiş hiçbir model kullanmadan**, art arda
gelen matematiksel süzgeçlerden geçirir. Her katman bağımsız bir fiziksel/
istatistiksel iz arar; içerik katmanlardan birine takılırsa kanıt birikir,
hiçbirine takılmazsa temiz sayılır.

    görüntü / video
          │
    ┌─────▼──────────────────────────────────────────────────────┐
    │ 1. FFT      genai_spektrum · moire                          │
    │            2x büyütme kafesi, güç yasası kırılması,         │
    │            ekran piksel ızgarası (moiré vurusu)             │
    ├────────────────────────────────────────────────────────────┤
    │ 2. DCT      dct_jpeg                                        │
    │            8x8 kuantalama kafesi, bölgesel sıkıştırma       │
    │            tutarsızlığı, yüz/arka plan q sapması            │
    ├────────────────────────────────────────────────────────────┤
    │ 3. KALINTI  residual · sensor_izi                           │
    │            R = I − G_σ*I momentleri, gradyan yön entropisi, │
    │            CFA/demosaic sensör izi (yüz ↔ arka plan)        │
    ├────────────────────────────────────────────────────────────┤
    │ 4. WAVELET  wavelet                                         │
    │            Haar LL/LH/HL/HH enerji-basıklık-entropi,        │
    │            ölçekler arası bozunum, yön asimetrisi           │
    ├────────────────────────────────────────────────────────────┤
    │ 5. BÜTÜNLÜK harman_siniri · zamansal_genai (video)          │
    │            yüz ovalinde dikiş izi, kare kare yeniden        │
    │            üretimin zamansal kararsızlığı                   │
    └─────┬──────────────────────────────────────────────────────┘
          ▼
      DeepfakeRaporu: 0-100 risk · karar · katman dökümü · kanıt · ısı haritası

Neden "süzgeç", neden tek bir model değil
-----------------------------------------
Her katman farklı bir ÜRETİM AİLESİNE duyarlıdır ve hiçbiri tek başına
yeterli değildir — bunu ölçtük (bkz. tools/kalibre_deepfake.py):
dyadik kafes yalnızca kopya bırakan büyütmeleri görür, bilinear büyütmeyi
göremez; güç yasası kırılması bant sınırlı üretimi görür ama kafesi görmez;
harmanlama sınırı yalnızca yüz yamasını görür, tam kare sentezini göremez;
CFA yalnızca izi güçlü korunmuş görüntülerde konuşabilir. Katmanları
üst üste koymak, tek tek kör noktaların birbirini kapatmasını sağlar.

Bu, eğitilmiş bir modelin YERİNE GEÇMEZ; ondan ÖNCE gelir. Süzgecin her
kararı bir ölçüme ve o ölçümün eşiğine kadar geri izlenebilir — model
hazırlanana kadar çalışan, hazırlandıktan sonra da onun kararını
denetleyebilen açıklanabilir bir temel sağlar.

PAD motorundan farkı
--------------------
`PadEngine` sunum saldırısı arar: birinin ekrandan/kağıttan kimlik
kandırması. Buradaki süzgeç içeriğin KENDİSİNİN üretilmiş/düzenlenmiş olup
olmadığını arar. Kanal kaydı ortaktır (`pad/channels/`), ağırlıklar ve karar
eşikleri ayrıdır: PAD'de moiré yıldızdır, burada moiré bir AYIRT EDİCİDİR —
güçlü moiré, "deepfake" yerine "ekran replay" demeyi gerektirir.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import channels as _channels
from . import fusion, heatmap
from .base import BaseChannel, kanal_olustur, kayitli_kanallar
from .io_utils import baglam_olustur
from .types import (
    KARAR_INCELE,
    KARAR_KABUL,
    KARAR_RED,
    SALDIRI_BELIRSIZ,
    SALDIRI_DEEPFAKE,
    SALDIRI_EKRAN_REPLAY,
    SALDIRI_YOK,
    SONUC_GERCEK,
    SONUC_SUPHELI,
    SONUC_YUKSEK_RISK,
    AnalysisContext,
    ChannelResult,
    PadReport,
)

# ---------------------------------------------------------------------------
# kanal ağırlıkları — deepfake yükü için
# ---------------------------------------------------------------------------
# PAD ağırlıklarından (fusion.VARSAYILAN_AGIRLIKLAR) farkı:
#   * `harman_siniri` ve `genai_spektrum` en ağır: doğrudan ÜRETİM izini
#     ölçerler, yeniden yakalamayı değil.
#   * `moire` burada da yüksek ağırlıklıdır ama rolü farklıdır: ateşlediğinde
#     saldırı türünü "ekran replay"e çevirir (bkz. `_saldiri_turu`), yani
#     deepfake iddiasını ZAYIFLATAN bir kanıt olarak da okunabilir.
#   * `sensor_izi` kapısını geçemediğinde confidence=0 verip kendini karardan
#     çıkarır; bu yüzden ağırlığı yüksek tutulabilir — konuştuğunda emindir.
DEEPFAKE_AGIRLIKLARI: dict[str, float] = {
    "harman_siniri": 1.5,
    "genai_spektrum": 1.4,
    "sensor_izi": 1.3,
    "zamansal_genai": 1.3,
    "wavelet": 1.2,
    "residual": 1.1,
    "dct_jpeg": 1.1,
    "moire": 1.0,
}

# --- karar eşikleri (0..100) -----------------------------------------------
# PAD'den (35 / 70) daha muhafazakâr: bir içeriği "üretilmiş" ilan etmenin
# bedeli, bir kimlik doğrulamayı insana yönlendirmenin bedelinden ağırdır.
ESIK_SUPHELI = 40.0
ESIK_YUKSEK = 72.0
# Bu güvenin altında sistem tek başına RED veremez; insan incelemesine yönlendirir.
MIN_RET_GUVENI = 0.40

# Bir katmanın "takıldı" sayılması için gereken katman skoru.
KATMAN_TAKILDI_ESIK = 0.50
# Moiré bu skorun üstündeyse (ve güvenilirse) bulgu ekran replay'e yorulur:
# ekrandan yeniden yakalanmış bir görüntüde üretim izleri de görünür, ama
# birincil açıklama fiziksel yeniden yakalamadır.
MOIRE_BASKINLIK_ESIK = 0.55
MOIRE_MIN_GUVEN = 0.40


@dataclass
class Katman:
    """Süzgecin bir katmanı: ad, yöntem özeti ve içindeki kanallar."""

    ad: str
    baslik: str
    yontem: str
    kanallar: tuple[str, ...]


KATMANLAR: tuple[Katman, ...] = (
    Katman(
        "fft",
        "FFT — frekans ızgarası",
        "2B Fourier: dyadik büyütme kafesi, azimutal güç yasası, moiré vurusu",
        ("genai_spektrum", "moire"),
    ),
    Katman(
        "dct",
        "DCT — sıkıştırma kafesi",
        "8x8 DCT: kuantalama kafesi, bölgesel tutarsızlık, yüz/arka plan q sapması",
        ("dct_jpeg",),
    ),
    Katman(
        "kalinti",
        "Kalıntı — yüksek geçiren artık",
        "R = I − G_σ*I momentleri, gradyan yön entropisi, CFA/demosaic sensör izi",
        ("residual", "sensor_izi"),
    ),
    Katman(
        "wavelet",
        "Wavelet — ölçek piramidi",
        "Haar DWT alt bantları: enerji/basıklık/entropi, ölçekler arası bozunum",
        ("wavelet",),
    ),
    Katman(
        "butunluk",
        "Bütünlük — dikiş ve zaman",
        "Yüz ovalinde harmanlama basamağı; videoda kare kare üretim kararsızlığı",
        ("harman_siniri", "zamansal_genai"),
    ),
)


@dataclass
class KatmanSonucu:
    """Bir süzgeç katmanının özeti."""

    ad: str
    baslik: str
    yontem: str
    skor: float = 0.0  # 0..1, güvenle ağırlıklı katman skoru
    guven: float = 0.0  # 0..1, katmanın toplam ölçüm güveni
    takildi: bool = False
    olculdu: bool = False  # katmanda güveni > 0 olan kanal var mı
    kanallar: list[str] = field(default_factory=list)
    atlanan: list[str] = field(default_factory=list)
    kanit: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "katman": self.ad,
            "baslik": self.baslik,
            "yontem": self.yontem,
            "skor": round(self.skor, 4),
            "guven": round(self.guven, 4),
            "takildi": self.takildi,
            "olculdu": self.olculdu,
            "kanallar": self.kanallar,
            "atlanan": self.atlanan,
            "kanit": self.kanit,
        }


@dataclass
class DeepfakeRaporu:
    """
    Süzgeç çıktısı.

    `pad` alanı, tüketici orkestratörün beklediği ortak sözleşmeyi üreten
    standart `PadReport`tur; `katmanlar` ise süzgecin adım adım dökümüdür.
    """

    pad: PadReport
    katmanlar: list[KatmanSonucu] = field(default_factory=list)

    @property
    def risk(self) -> float:
        return self.pad.risk_score

    @property
    def karar(self) -> str:
        return self.pad.decision

    def to_contract(self) -> dict[str, Any]:
        """Ortak sözleşme + `suzgec` anahtarı altında katman dökümü."""
        sozlesme = self.pad.to_contract()
        sozlesme["suzgec"] = {
            "tur": "matematiksel_deepfake_suzgeci",
            "model_kullanildi": False,
            "takilan_katman_sayisi": sum(1 for k in self.katmanlar if k.takildi),
            "olculen_katman_sayisi": sum(1 for k in self.katmanlar if k.olculdu),
            "katmanlar": [k.to_dict() for k in self.katmanlar],
        }
        return sozlesme


def _katman_ozeti(katman: Katman, sonuclar: dict[str, ChannelResult]) -> KatmanSonucu:
    """
    Bir katmanın kanallarını güvenle ağırlıklandırarak özetler.

    Katman skoru, kanalların ağırlık×güven ile ağırlıklandırılmış ortalaması
    ile en güçlü tekil kanalın ortasıdır. Ortalama uzlaşmayı, maksimum ise
    tek bir kesin izin (ör. net bir dikiş) katmanı yakmasını temsil eder —
    füzyondaki aynı fikrin katman ölçeğindeki karşılığı.
    """
    ozet = KatmanSonucu(ad=katman.ad, baslik=katman.baslik, yontem=katman.yontem)
    toplam_katki = 0.0
    toplam_skor = 0.0
    en_guclu: ChannelResult | None = None

    for ad in katman.kanallar:
        r = sonuclar.get(ad)
        if r is None:
            continue
        if r.confidence <= 0.0 or r.error is not None:
            ozet.atlanan.append(ad)
            continue
        ozet.kanallar.append(ad)
        katki = float(DEEPFAKE_AGIRLIKLARI.get(ad, 1.0)) * float(r.confidence)
        toplam_katki += katki
        toplam_skor += katki * float(r.attack_score)
        if en_guclu is None or r.attack_score > en_guclu.attack_score:
            en_guclu = r

    if toplam_katki <= 0.0 or en_guclu is None:
        ozet.kanit = "Bu katmanda ölçüm yapılamadı (kanallar güven üretemedi)."
        return ozet

    ortalama = toplam_skor / toplam_katki
    ozet.olculdu = True
    ozet.skor = float(np.clip(0.5 * ortalama + 0.5 * float(en_guclu.attack_score), 0.0, 1.0))
    # Katman güveni: içindeki kanalların ağırlıkça ne kadarının konuşabildiği.
    olabilecek = sum(float(DEEPFAKE_AGIRLIKLARI.get(a, 1.0)) for a in katman.kanallar)
    ozet.guven = float(np.clip(toplam_katki / max(olabilecek, 1e-9), 0.0, 1.0))
    ozet.takildi = bool(ozet.skor >= KATMAN_TAKILDI_ESIK)
    ozet.kanit = en_guclu.evidence[0] if en_guclu.evidence else ""
    return ozet


def _saldiri_turu(sonuclar: list[ChannelResult], risk: float) -> str:
    """
    Süzgecin saldırı türü kararı.

    Deepfake yükünde ayrım şudur: güçlü ve güvenilir bir moiré tepesi, ekran
    piksel ızgarasının FİZİKSEL imzasıdır — içerik ekrandan yeniden
    yakalanmıştır. Böyle bir kadrajda üretim izleri de görünür (yeniden
    yakalama yeniden örnekleme demektir), ama birincil ve daha somut açıklama
    replay'dir. Bu ayrımı yapmamak, her ekran fotoğrafını "deepfake" ilan
    etmek olurdu.
    """
    if risk < ESIK_SUPHELI:
        return SALDIRI_YOK
    moire = next((r for r in sonuclar if r.name == "moire"), None)
    if (
        moire is not None
        and moire.error is None
        and moire.confidence >= MOIRE_MIN_GUVEN
        and moire.attack_score >= MOIRE_BASKINLIK_ESIK
    ):
        return SALDIRI_EKRAN_REPLAY
    # Üretim izlerinden en az biri gerçekten konuşuyor mu?
    uretim = [
        r
        for r in sonuclar
        if r.name in ("genai_spektrum", "harman_siniri", "sensor_izi", "zamansal_genai")
        and r.error is None
        and r.confidence > 0.0
        and r.attack_score >= KATMAN_TAKILDI_ESIK
    ]
    if uretim:
        return SALDIRI_DEEPFAKE
    return SALDIRI_BELIRSIZ


def _karar_ver(risk: float, guven: float) -> tuple[str, str]:
    if risk < ESIK_SUPHELI:
        return SONUC_GERCEK, KARAR_KABUL
    if risk < ESIK_YUKSEK:
        return SONUC_SUPHELI, KARAR_INCELE
    if guven < MIN_RET_GUVENI:
        return SONUC_YUKSEK_RISK, KARAR_INCELE
    return SONUC_YUKSEK_RISK, KARAR_RED


def _aciklama(
    risk: float, saldiri: str, katmanlar: list[KatmanSonucu], video_mu: bool
) -> str:
    takilan = [k for k in katmanlar if k.takildi]
    olculen = [k for k in katmanlar if k.olculdu]
    tur = "Video" if video_mu else "Görüntü"
    dokum = (
        ", ".join(f"{k.baslik.split(' — ')[0]} ({k.skor:.2f})" for k in takilan)
        if takilan
        else "yok"
    )

    if risk < ESIK_SUPHELI:
        if takilan:
            return (
                f"{tur} süzgecin {len(olculen)} ölçülebilen katmanından "
                f"{len(takilan)} tanesinde iz bıraktı ({dokum}), ancak bulgular "
                f"kabul eşiğini aşacak kütleye ulaşmadı; risk {risk:.0f}/100. "
                f"Diğer katmanlar temiz. Model kullanılmadı."
            )
        return (
            f"{tur} matematiksel süzgecin {len(olculen)} ölçülebilen katmanının "
            f"hiçbirinde üretim izi bırakmadı; risk {risk:.0f}/100. Model kullanılmadı."
        )
    if risk < ESIK_YUKSEK:
        return (
            f"{tur} süzgecin {len(takilan)}/{len(olculen)} katmanında iz bıraktı; "
            f"risk {risk:.0f}/100 ile şüpheli bölgede. Takılan katmanlar: {dokum}. "
            f"Bulgular tek bir üretim ailesinde toplanmıyor — insan incelemesi önerilir."
        )
    if saldiri == SALDIRI_EKRAN_REPLAY:
        return (
            f"{tur} yüksek riskli ({risk:.0f}/100) ancak baskın imza EKRAN "
            f"IZGARASIDIR: içerik bir ekrandan yeniden yakalanmış görünüyor. "
            f"Takılan katmanlar: {dokum}. Üretim izleri yeniden yakalamanın "
            f"kendisinden de kaynaklanabilir."
        )
    return (
        f"{tur} yüksek olasılıkla üretilmiş ya da düzenlenmiştir; risk "
        f"{risk:.0f}/100. Süzgecin {len(takilan)}/{len(olculen)} katmanı takıldı: {dokum}."
    )


class DeepfakeSuzgeci:
    """
    Matematiksel deepfake süzgeci.

    Kullanım:
        from pad.deepfake import DeepfakeSuzgeci
        suzgec = DeepfakeSuzgeci()
        rapor = suzgec.dosya("supheli.jpg", pano_yolu="pano.png")
        print(rapor.risk, rapor.karar)
        disari = rapor.to_contract()   # ortak JSON + katman dökümü
    """

    def __init__(self, kanallar: list[str] | None = None) -> None:
        adlar = kanallar or list(_channels.DEEPFAKE_SIRA)
        bilinmeyen = [a for a in adlar if a not in kayitli_kanallar()]
        if bilinmeyen:
            raise ValueError(f"bilinmeyen kanal(lar): {bilinmeyen}")
        self.kanal_adlari = adlar
        self.kanallar: list[BaseChannel] = [kanal_olustur(a) for a in adlar]

    # --- çekirdek ---------------------------------------------------------
    def calistir(
        self,
        ctx: AnalysisContext,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
    ) -> DeepfakeRaporu:
        t0 = time.perf_counter()
        sonuclar = [k.analyze(ctx) for k in self.kanallar]
        sure_ms = (time.perf_counter() - t0) * 1000.0

        risk, guven, paylar = fusion.fuzyon(sonuclar, DEEPFAKE_AGIRLIKLARI)
        saldiri = _saldiri_turu(sonuclar, risk)
        sonuc, karar = _karar_ver(risk, guven)

        ad_haritasi = {r.name: r for r in sonuclar}
        katmanlar = [_katman_ozeti(k, ad_haritasi) for k in KATMANLAR]

        aciklama = _aciklama(risk, saldiri, katmanlar, ctx.video_mu)
        _ana, kanitlar = fusion.aciklama_uret(sonuclar, risk, saldiri, paylar)

        rapor = PadReport(
            risk_score=risk,
            result=sonuc,
            decision=karar,
            attack_type=saldiri,
            confidence=guven,
            explanation=aciklama,
            evidence=kanitlar,
            channels=list(sonuclar),
            kaynak=ctx.kaynak,
            elapsed_ms=sure_ms,
            errors=[f"{r.name}: {r.error}" for r in sonuclar if r.error],
        )

        birincil = ctx.primary.bgr
        heat = self._isi_harmanla(sonuclar, birincil.shape[:2])
        if isi_haritasi_yolu:
            cv2.imwrite(isi_haritasi_yolu, heatmap.kapla(birincil, heat, alpha=0.55))
            rapor.heatmap_path = isi_haritasi_yolu
        if pano_yolu:
            cv2.imwrite(pano_yolu, heatmap.rapor_gorseli(birincil, heat, rapor))
            if not rapor.heatmap_path:
                rapor.heatmap_path = pano_yolu
        self._son_heat = heat
        return DeepfakeRaporu(pad=rapor, katmanlar=katmanlar)

    # --- kolaylık ---------------------------------------------------------
    def dosya(
        self,
        yol: str,
        isi_haritasi_yolu: str | None = None,
        pano_yolu: str | None = None,
        max_kare: int = 60,
        atlama: int = 1,
    ) -> DeepfakeRaporu:
        ctx = baglam_olustur(yol, max_kare=max_kare, atlama=atlama)
        return self.calistir(ctx, isi_haritasi_yolu=isi_haritasi_yolu, pano_yolu=pano_yolu)

    def son_isi_haritasi(self) -> np.ndarray | None:
        return getattr(self, "_son_heat", None)

    # --- yardımcı ---------------------------------------------------------
    @staticmethod
    def _isi_harmanla(sonuclar: list[ChannelResult], sekil: tuple[int, int]) -> np.ndarray:
        """
        `heatmap.harmanla` ile aynı karışım, ama DEEPFAKE ağırlıklarıyla.

        Ortak modül PAD ağırlıklarına bağlı olduğu için burada aynı formül
        deepfake ağırlık tablosuyla uygulanır: ısı haritası, karara katkı
        veren kanalları yansıtmalıdır.
        """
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
            katki = float(DEEPFAKE_AGIRLIKLARI.get(r.name, 1.0)) * r.confidence * r.attack_score
            if katki <= 0:
                continue
            toplam += katki * hm
            enbuyuk = np.maximum(enbuyuk, hm * min(1.0, katki))
            agirlik_top += katki
        if agirlik_top <= 0:
            return toplam
        return np.clip(0.5 * (toplam / agirlik_top) + 0.5 * enbuyuk, 0.0, 1.0).astype(np.float32)
