"""
Yeniden sıkıştırma (double JPEG) / ELA ve GenAI artefaktı kanalı.

Fizik ve matematik gerekçesi
----------------------------
JPEG, görüntüyü 8x8 bloklara ayırıp her bloğun DCT katsayılarını bir
kuantalama tablosuyla böler. Bu iki gözlemlenebilir iz bırakır:

1) **Blok ızgarası (blockiness).** Kuantalama her bloğu bağımsız yuvarladığı
   için komşu blokların sınırında küçük bir DC/AC süreksizliği oluşur. Bu
   süreksizlik uzamsal olarak 8 piksellik periyoda kilitlidir: yatay/dikey
   komşu-fark profilinin 8'lik fazlarından biri diğerlerinden sistematik
   olarak yüksektir. Ekrandan tekrar çekilen, yeniden kaydedilen ya da bir
   üretim/düzenleme hattından geçen görüntüler ikinci (bazen üçüncü) kez
   kuantalandığı için bu ızgara enerjisi belirgin biçimde artar
   (Fan & de Queiroz, "Identification of bitmap compression history: JPEG
   detection and quantizer estimation", IEEE TIP 2003).

2) **ELA — Error Level Analysis.** Görüntü bilinen bir kaliteyle (burada 90)
   yeniden kodlanıp çıkarıldığında, kuantalama kafesine zaten oturmuş
   bölgeler küçük hata, taze/yeniden örneklenmiş (yapıştırılmış, GenAI ile
   üretilmiş, yeniden ölçeklenmiş) bölgeler büyük hata verir. Tek kaynaklı
   doğal bir fotoğrafta hata seviyesi sahne boyunca benzerdir; yüz bölgesi
   ile arka planın hata seviyesi ayrışıyorsa bu bir birleştirme/üretim
   kanıtıdır (Krawetz, "A Picture's Worth: Digital Image Analysis and
   Forensics", Black Hat 2007).

3) **Gürültü artığı (noise residual).** Sensör gürültüsü (PRNU + okuma
   gürültüsü) tüm karede benzer istatistiğe sahiptir. Difüzyon/GAN ile
   üretilen ya da güçlü yeniden kuantalamadan geçen bölgelerde yüksek
   frekanslı bileşen bastırılır; residual = görüntü - medyan(3x3) haritasının
   blok bazlı standart sapması sahne içinde tutarsızlaşır. Tutarsızlığı
   dayanıklı (yüzdelik tabanlı) bir değişim katsayısıyla ölçeriz
   (Lyu & Farid, "Steganalysis using higher-order image statistics",
   IEEE TIFS 2006 — yerel yüksek-frekans istatistiği tutarlılığı fikri).

Kanal tek kareyle çalışır (requires_video=False) ve saldırı ipucu olarak
`deepfake_genai` üretir; blok ızgarası tek başına yüksekse bu aynı zamanda
yeniden yakalama (replay/baskı) lehine de kanıttır, füzyon diğer kanallarla
birlikte yorumlar.

Dürüstlük notu: kaynak kayıpsız bir formatsa (PNG/BMP/TIFF) dosyanın kendi
geçmişi JPEG olabilir; ölçüm hâlâ anlamlıdır ama saldırı kanıtı olarak
zayıflar — güven bilinçli olarak düşürülür. Video karelerinde de kodek kendi
blok yapısını bıraktığı için güven düşürülür.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

from ..base import BaseChannel, kanal_kaydet
from ..io_utils import gri, normalize01, sigmoid_esik
from ..types import SALDIRI_DEEPFAKE, AnalysisContext, ChannelResult

# --- ELA parametreleri -----------------------------------------------------
# 90: tipik kamera/telefon çıktısının (q≈85-95) hemen üstünde bir kalite.
# Daha düşük seçilirse her piksel büyük hata verir ve ayrım kaybolur.
ELA_KALITE = 90

# Yüz/arka plan ELA oranının 1'den sapması: max(oran, 1/oran) >= 1.
# Tek kaynaklı doğal görüntülerde ölçtüğümüz bant 1.00-1.30'dur; 1.45 üstü
# yüzün arka plandan farklı bir sıkıştırma/üretim geçmişi taşıdığına işaret eder.
ELA_ORAN_ESIK = 1.45
ELA_ORAN_KESKINLIK = 5.0

# --- blok ızgarası parametreleri -------------------------------------------
JPEG_BLOK = 8  # JPEG DCT blok kenarı
# Izgara oranı = en güçlü 8'lik fazın ortalama sınır farkı / diğer 7 fazın ortalaması.
# Hiç blok yapısı yoksa 1.0'a yakındır (örnekleme gürültüsüyle ~1.02-1.10).
# 1.20 eşiği: tek kez kodlanmış q>=90 görüntülerde altında, yeniden kodlanmış
# (q<=60) görüntülerde belirgin biçimde üstünde kalır.
GRID_ESIK = 1.20
GRID_KESKINLIK = 12.0
# Izgara profili için en az bu kadar sınır sütunu/satırı gerekir (8 faz x 4 tekrar).
MIN_IZGARA_SINIRI = 32

# --- gürültü artığı parametreleri ------------------------------------------
RESIDUAL_BLOK = 16  # yerel gürültü istatistiği penceresi
# Dayanıklı değişim katsayısı = (p90 - p10) / medyan.
# Homojen sensör gürültüsünde 1.0 civarı; bölgesel olarak bastırılmış
# (GenAI / ağır yeniden kuantalama) yüksek frekansta 2.0+ değerler görülür.
RESIDUAL_CV_ESIK = 2.00
RESIDUAL_CV_KESKINLIK = 1.6

# --- füzyon ağırlıkları ----------------------------------------------------
# Izgara en spesifik ve en az yanlış alarm veren ölçüm olduğu için en ağır.
AGIRLIK_GRID = 0.45
AGIRLIK_ELA = 0.30
AGIRLIK_RESIDUAL = 0.25

# --- güven parametreleri ---------------------------------------------------
GUVEN_TABAN = 0.85
KAYIPSIZ_UZANTILAR = {".png", ".bmp", ".tif", ".tiff"}
GUVEN_KAYIPSIZ_TAVAN = 0.50  # kayıpsız kaynakta JPEG izi dosyanın geçmişinden gelebilir
GUVEN_VIDEO_CARPANI = 0.70  # video kodeği de 8x8 blok bırakır
MIN_KENAR = 240  # bu kenarın altında ızgara/ELA istatistiği zayıflar
COK_KUCUK_KENAR = 120


def _izgara_orani(profil: np.ndarray) -> tuple[float, int]:
    """
    8-periyotlu ızgara enerjisi oranı.

    `profil[i]`, i ve i+1 numaralı komşu piksel dizileri arasındaki ortalama
    mutlak farktır. Profil 8'lik fazlara bölünür; en güçlü fazın ortalaması
    diğer 7 fazın ortalamasına bölünür. Faz aranması, görüntü JPEG sonrası
    kırpıldığında ızgaranın kaymış olma ihtimalini karşılar.

    Döndürür: (oran >= ~1.0, baskın faz).
    """
    n = int(profil.size)
    if n < MIN_IZGARA_SINIRI:
        return 1.0, -1
    kirpik = profil[: (n // JPEG_BLOK) * JPEG_BLOK].reshape(-1, JPEG_BLOK)
    faz_ort = kirpik.mean(axis=0).astype(np.float64)
    faz = int(np.argmax(faz_ort))
    digerleri = float(np.mean(np.delete(faz_ort, faz)))
    if digerleri <= 1e-6:
        return 1.0, faz
    return float(faz_ort[faz] / digerleri), faz


def _blok_std_haritasi(residual: np.ndarray, blok: int = RESIDUAL_BLOK) -> np.ndarray | None:
    """Artık görüntünün blok bazlı standart sapma haritası (bh x bw)."""
    h, w = residual.shape[:2]
    bh, bw = h // blok, w // blok
    if bh < 2 or bw < 2:
        return None
    kirpik = residual[: bh * blok, : bw * blok].astype(np.float32)
    bloklar = kirpik.reshape(bh, blok, bw, blok).transpose(0, 2, 1, 3).reshape(bh, bw, blok * blok)
    return bloklar.std(axis=2).astype(np.float32)


@kanal_kaydet
class CompressionChannel(BaseChannel):
    """Yeniden sıkıştırma izi, ELA tutarsızlığı ve yerel gürültü anomalisi."""

    name = "sikistirma"
    requires_video = False
    default_weight = 0.8
    aciklama = (
        "JPEG 8x8 blok ızgarası, Error Level Analysis ve gürültü artığı "
        "istatistiğiyle yeniden sıkıştırma / GenAI manipülasyon izi arar."
    )

    def _analyze(self, ctx: AnalysisContext) -> ChannelResult:
        kare = ctx.primary
        bgr = kare.bgr
        if bgr.ndim == 2:  # gri gelirse 3 kanala çıkar (imencode tutarlılığı)
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        H, W = bgr.shape[:2]
        olcumler: dict[str, float] = {"genislik": float(W), "yukseklik": float(H)}

        # --- 1) ELA: bilinen kaliteyle yeniden kodla-çöz, mutlak fark --------
        ok, tampon = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), ELA_KALITE])
        if not ok:
            return ChannelResult(
                name=self.name,
                confidence=0.0,
                attack_hint=SALDIRI_DEEPFAKE,
                error="JPEG yeniden kodlama başarısız",
                metrics=olcumler,
            )
        yeniden = cv2.imdecode(tampon, cv2.IMREAD_COLOR)
        fark = cv2.absdiff(bgr.astype(np.int16), yeniden.astype(np.int16)).astype(np.float32)
        ela = fark.max(axis=2)  # kanal başına en büyük hata (0..255)

        ela_ortalama = float(ela.mean())
        ela_std = float(ela.std())
        ela_p99 = float(np.percentile(ela, 99.0))

        # Yüz bölgesi ile arka planın hata seviyesi karşılaştırması.
        yuz_var = kare.face_bbox is not None
        if yuz_var:
            x, y, w, h = kare.face_bbox
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(W, int(x + w)), min(H, int(y + h))
        else:
            # Yüz yoksa kare merkezindeki %50'lik bölgeyi vekil olarak kullan.
            x0, x1 = int(W * 0.25), int(W * 0.75)
            y0, y1 = int(H * 0.25), int(H * 0.75)
        maske = np.zeros((H, W), dtype=bool)
        if x1 > x0 and y1 > y0:
            maske[y0:y1, x0:x1] = True
        yuz_piksel = int(maske.sum())
        arkaplan_piksel = int(maske.size - yuz_piksel)
        if yuz_piksel > 64 and arkaplan_piksel > 64:
            ela_yuz = float(ela[maske].mean())
            ela_arkaplan = float(ela[~maske].mean())
            oran = (ela_yuz + 1e-3) / (ela_arkaplan + 1e-3)
            # Her iki yön de şüphelidir: yüz daha temiz de olabilir, daha gürültülü de.
            ela_oran_sapma = float(max(oran, 1.0 / oran))
        else:
            ela_yuz = ela_arkaplan = ela_ortalama
            oran = 1.0
            ela_oran_sapma = 1.0

        # --- 2) blok ızgarası: yatay ve dikey ayrı ---------------------------
        g = gri(bgr).astype(np.float32)
        yatay_profil = np.abs(np.diff(g, axis=1)).mean(axis=0)  # sütun sınırları
        dikey_profil = np.abs(np.diff(g, axis=0)).mean(axis=1)  # satır sınırları
        grid_yatay, faz_yatay = _izgara_orani(yatay_profil)
        grid_dikey, faz_dikey = _izgara_orani(dikey_profil)
        grid_enerji = float(0.5 * (grid_yatay + grid_dikey))
        izgara_olculebilir = faz_yatay >= 0 and faz_dikey >= 0

        # --- 3) gürültü artığı ve yerel tutarlılık ---------------------------
        medyan = cv2.medianBlur(gri(bgr), 3).astype(np.float32)
        residual = gri(bgr).astype(np.float32) - medyan
        std_harita = _blok_std_haritasi(residual)
        if std_harita is not None:
            degerler = std_harita.ravel()
            medyan_std = float(np.median(degerler))
            p10, p90 = (float(v) for v in np.percentile(degerler, [10.0, 90.0]))
            # Dayanıklı değişim katsayısı: uç blokları (parlama, keskin kenar)
            # dışlamak için std yerine yüzdelik açıklığı kullanılır.
            residual_cv = float((p90 - p10) / (medyan_std + 1e-3))
            residual_ortalama = float(degerler.mean())
        else:
            std_harita = None
            medyan_std = float(np.abs(residual).mean())
            p10 = p90 = medyan_std
            residual_cv = 0.0
            residual_ortalama = medyan_std

        # --- 4) skorlama -----------------------------------------------------
        skor_grid = sigmoid_esik(grid_enerji, GRID_ESIK, GRID_KESKINLIK)
        skor_ela = sigmoid_esik(ela_oran_sapma, ELA_ORAN_ESIK, ELA_ORAN_KESKINLIK)
        skor_residual = sigmoid_esik(residual_cv, RESIDUAL_CV_ESIK, RESIDUAL_CV_KESKINLIK)

        agirliklar = [AGIRLIK_GRID, AGIRLIK_ELA, AGIRLIK_RESIDUAL]
        skorlar = [skor_grid, skor_ela, skor_residual]
        if not izgara_olculebilir:  # profil çok kısa: ızgara terimini çıkar
            agirliklar[0] = 0.0
        if std_harita is None:  # blok haritası kurulamadı: residual terimini çıkar
            agirliklar[2] = 0.0
        toplam_agirlik = float(sum(agirliklar))
        if toplam_agirlik <= 1e-6:
            attack_score = float(skor_ela)
        else:
            attack_score = float(sum(a * s for a, s in zip(agirliklar, skorlar)) / toplam_agirlik)

        # --- 5) ısı haritası: ELA ile yerel gürültü anomalisinin maksimumu ----
        ela_isi = cv2.GaussianBlur(ela, (0, 0), sigmaX=1.5)
        # Üst kuyruğu kırp: tek bir parlak kenar tüm haritayı ezmesin.
        ust = float(np.percentile(ela_isi, 99.5))
        if ust > 1e-6:
            ela_isi = np.clip(ela_isi / ust, 0.0, 1.0)
        else:
            ela_isi = np.zeros_like(ela_isi)
        if std_harita is not None:
            # Yerelde beklenenden SAPMA (iki yönlü) manipülasyon işaretidir.
            sapma = np.abs(std_harita - medyan_std)
            res_isi = cv2.resize(normalize01(sapma), (W, H), interpolation=cv2.INTER_CUBIC)
            res_isi = cv2.GaussianBlur(res_isi, (0, 0), sigmaX=2.0)
        else:
            res_isi = np.zeros((H, W), dtype=np.float32)
        heatmap = np.maximum(ela_isi, res_isi).astype(np.float32)
        heatmap = np.clip(heatmap, 0.0, 1.0)

        # --- 6) güven --------------------------------------------------------
        uzanti = os.path.splitext(ctx.kaynak)[1].lower()
        guven = GUVEN_TABAN
        kanit: list[str] = []
        if uzanti in KAYIPSIZ_UZANTILAR:
            guven = min(guven, GUVEN_KAYIPSIZ_TAVAN)
            kanit.append(
                f"Kaynak kayıpsız ({uzanti}); JPEG izi dosyanın kendi geçmişinden "
                f"gelebilir, güven {GUVEN_KAYIPSIZ_TAVAN:.2f} ile sınırlandı."
            )
        if ctx.video_mu or str(ctx.meta.get("tur", "")) == "video":
            guven *= GUVEN_VIDEO_CARPANI
            kanit.append("Video kaynağı: kodek de 8x8 blok bıraktığı için güven düşürüldü.")
        kisa_kenar = min(H, W)
        if kisa_kenar < COK_KUCUK_KENAR:
            guven *= 0.35
        elif kisa_kenar < MIN_KENAR:
            guven *= 0.60
        if not yuz_var:
            guven *= 0.85  # ELA oranı yüz yerine merkez bölge vekiliyle hesaplandı
        if not izgara_olculebilir or std_harita is None:
            guven *= 0.55
        guven = float(np.clip(guven, 0.0, 1.0))

        # --- kanıt cümleleri --------------------------------------------------
        kanit.insert(
            0,
            f"8x8 ızgara enerjisi {grid_enerji:.2f} (yatay {grid_yatay:.2f}, "
            f"dikey {grid_dikey:.2f}); 1.00 blok izi yok demektir.",
        )
        if ela_oran_sapma >= 1.20:
            kanit.append(
                f"ELA yüz/arka plan oranı {oran:.2f} (sapma {ela_oran_sapma:.2f}): "
                f"yüz bölgesi farklı sıkıştırma geçmişi gösteriyor."
            )
        else:
            kanit.append(
                f"ELA seviyesi sahne genelinde tutarlı (yüz {ela_yuz:.2f} / "
                f"arka plan {ela_arkaplan:.2f})."
            )
        if residual_cv >= RESIDUAL_CV_ESIK:
            kanit.append(
                f"Yerel gürültü artığı tutarsız (değişim katsayısı {residual_cv:.2f}), "
                f"bölgesel yeniden üretim/kuantalama işareti."
            )
        kanit = kanit[:3]

        olcumler.update(
            {
                "ela_ortalama": ela_ortalama,
                "ela_std": ela_std,
                "ela_p99": ela_p99,
                "ela_yuz_ortalama": ela_yuz,
                "ela_arkaplan_ortalama": ela_arkaplan,
                "ela_yuz_arkaplan_orani": float(oran),
                "ela_oran_sapma": ela_oran_sapma,
                "grid_enerji": grid_enerji,
                "grid_yatay": float(grid_yatay),
                "grid_dikey": float(grid_dikey),
                "grid_faz_yatay": float(faz_yatay),
                "grid_faz_dikey": float(faz_dikey),
                "residual_ortalama": residual_ortalama,
                "residual_medyan_std": medyan_std,
                "residual_p10": p10,
                "residual_p90": p90,
                "residual_degisim_katsayisi": residual_cv,
                "skor_grid": skor_grid,
                "skor_ela": skor_ela,
                "skor_residual": skor_residual,
                "yuz_bulundu": float(yuz_var),
            }
        )

        return ChannelResult(
            name=self.name,
            attack_score=attack_score,
            confidence=guven,
            evidence=kanit,
            metrics=olcumler,
            heatmap=heatmap,
            attack_hint=SALDIRI_DEEPFAKE,
        )
