"""
PAD Engine REST servisi (FastAPI).

Gereksinim: "Sonuçların ortak orkestrasyon sistemine API üzerinden
aktarılması" ve ortak uzman araç sözleşmesi. Bu servis, tüketici orkestratörün
çağıracağı standart uçları sağlar.

Uçlar:
    GET  /saglik    -> servis durumu, model sürümü, kayıtlı kanallar
    GET  /sozlesme  -> ortak uzman araç sözleşmesi (örnek şema)
    POST /analiz    -> görüntü/video analiz et, PadReport.to_contract() döndür

Çalıştırma:
    py -3 -m uvicorn service.app:app --host 0.0.0.0 --port 8010 --reload
"""

from __future__ import annotations

import base64
import os
import sys
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pad.base import kayitli_kanallar  # noqa: E402
from pad.deepfake import DeepfakeSuzgeci  # noqa: E402
from pad.engine import PadEngine  # noqa: E402
from pad.heatmap import kapla  # noqa: E402
from pad.io_utils import baglam_bytes, png_base64  # noqa: E402
from pad.types import MODEL_VERSION, TOOL_NAME  # noqa: E402

app = FastAPI(title="PAD Engine", version=MODEL_VERSION,
              description="Presentation Attack Detection uzman aracı")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_MOTOR: PadEngine | None = None
_SUZGEC: DeepfakeSuzgeci | None = None


def motor() -> PadEngine:
    global _MOTOR
    if _MOTOR is None:
        _MOTOR = PadEngine()
    return _MOTOR


def suzgec() -> DeepfakeSuzgeci:
    """Deepfake matematiksel süzgeci (5 katman, model yok)."""
    global _SUZGEC
    if _SUZGEC is None:
        _SUZGEC = DeepfakeSuzgeci()
    return _SUZGEC


class Base64Girdi(BaseModel):
    base64: str
    dosya_adi: str = "yukleme.png"
    isi_haritasi: bool = False


VIDEO_UZANTILARI = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@app.get("/saglik")
def saglik():
    from pad.channels import DEEPFAKE_SIRA, VARSAYILAN_SIRA
    from pad.deepfake import KATMANLAR

    return {
        "durum": "ayakta",
        "arac": TOOL_NAME,
        "model_surumu": MODEL_VERSION,
        "model_kullanildi": False,
        "kanallar": kayitli_kanallar(),
        "pad_kanallari": list(VARSAYILAN_SIRA),
        "deepfake_kanallari": list(DEEPFAKE_SIRA),
        "deepfake_katmanlari": [
            {"ad": k.ad, "baslik": k.baslik, "kanallar": list(k.kanallar)}
            for k in KATMANLAR
        ],
    }


@app.get("/sozlesme")
def sozlesme():
    """tüketici orkestratör için ortak uzman araç sözleşmesi (örnek)."""
    return {
        "aciklama": "Ortak uzman araç JSON sözleşmesi — PadReport.to_contract() çıktısı",
        "ornek": {
            "islem_no": "uuid",
            "arac": TOOL_NAME,
            "model_surumu": MODEL_VERSION,
            "analiz_sonucu": "GERCEK | SUPHELI | YUKSEK_RISK",
            "saldiri_turu": "yok | video_replay_ekran | poster_baski | maske | "
                            "3d_baski_kafa | deepfake_genai | belirsiz",
            "risk_skoru": "0..100",
            "guven_skoru": "0..1",
            "karar": "KABUL | INSAN_INCELEMESI | RED",
            "aciklama": "Türkçe açıklama",
            "kanit": ["kanal bazlı kanıt cümleleri"],
            "isi_haritasi": "yol veya base64 (isteğe bağlı)",
            "kanallar": ["kanal detayları"],
            "islem_suresi_ms": "float",
            "hatalar": ["varsa"],
        },
    }


def _analiz_et(ctx, isi_iste: bool) -> dict:
    m = motor()
    rapor = m.calistir(ctx)
    cikti = rapor.to_contract()
    if isi_iste:
        heat = m.son_isi_haritasi()
        if heat is not None:
            kapli = kapla(ctx.primary.bgr, heat, alpha=0.55)
            cikti["isi_haritasi_png_base64"] = png_base64(kapli)
    return cikti


# NOT: FastAPI'de tek uçta hem multipart dosya hem JSON body 422 üretir; bu
# yüzden dosya yükleme ve base64 iki ayrı uca bölünmüştür.
@app.post("/analiz")
async def analiz(dosya: UploadFile = File(...), isi_haritasi: bool = False):
    """Multipart dosya (görüntü veya video) ile analiz."""
    from pad.io_utils import baglam_olustur

    veri = await dosya.read()
    ad = dosya.filename or "yukleme"
    uzanti = os.path.splitext(ad)[1].lower()
    if uzanti in VIDEO_UZANTILARI:
        with tempfile.NamedTemporaryFile(delete=False, suffix=uzanti) as tf:
            tf.write(veri)
            gecici = tf.name
        try:
            ctx = baglam_olustur(gecici)
            return _analiz_et(ctx, isi_haritasi)
        finally:
            try:
                os.unlink(gecici)
            except OSError:
                pass
    try:
        ctx = baglam_bytes(veri, ad)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _analiz_et(ctx, isi_haritasi)


@app.post("/analiz_base64")
def analiz_base64(girdi: Base64Girdi):
    """JSON gövdesinde base64 kodlu görüntü ile analiz (tarayıcı/orkestratör için)."""
    try:
        ham = base64.b64decode(girdi.base64)
        ctx = baglam_bytes(ham, girdi.dosya_adi)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"base64 çözülemedi: {e}")
    return _analiz_et(ctx, girdi.isi_haritasi)


def _suzgec_calistir(ctx, isi_iste: bool) -> dict:
    s = suzgec()
    rapor = s.calistir(ctx)
    cikti = rapor.to_contract()
    if isi_iste:
        heat = s.son_isi_haritasi()
        if heat is not None:
            kapli = kapla(ctx.primary.bgr, heat, alpha=0.55)
            cikti["isi_haritasi_png_base64"] = png_base64(kapli)
    return cikti


@app.post("/deepfake_base64")
def deepfake_base64(girdi: Base64Girdi):
    """
    Deepfake matematiksel süzgeci — tarayıcı demosunun kullandığı uç.

    `/analiz_base64`ten farkı: sunum saldırısı motoru yerine 5 katmanlı
    deepfake süzgecini çalıştırır ve sözleşmeye `suzgec` anahtarı altında
    katman dökümünü ekler.
    """
    try:
        ham = base64.b64decode(girdi.base64)
        ctx = baglam_bytes(ham, girdi.dosya_adi)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"base64 çözülemedi: {e}")
    return _suzgec_calistir(ctx, girdi.isi_haritasi)


@app.post("/deepfake")
async def deepfake(dosya: UploadFile = File(...), isi_haritasi: bool = False):
    """Multipart dosya (görüntü veya video) ile deepfake süzgeci."""
    from pad.io_utils import baglam_olustur

    veri = await dosya.read()
    ad = dosya.filename or "yukleme"
    uzanti = os.path.splitext(ad)[1].lower()
    if uzanti in VIDEO_UZANTILARI:
        with tempfile.NamedTemporaryFile(delete=False, suffix=uzanti) as tf:
            tf.write(veri)
            gecici = tf.name
        try:
            return _suzgec_calistir(baglam_olustur(gecici), isi_haritasi)
        finally:
            try:
                os.unlink(gecici)
            except OSError:
                pass
    try:
        ctx = baglam_bytes(veri, ad)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _suzgec_calistir(ctx, isi_haritasi)


# çalıştırma: py -3 -m uvicorn service.app:app --host 0.0.0.0 --port 8010 --reload
