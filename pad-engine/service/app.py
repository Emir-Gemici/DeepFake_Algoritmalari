"""
PAD Engine REST servisi (FastAPI).

Hem sunum saldırısı (PAD) motorunu, hem 5 katmanlı modelsiz deepfake süzgecini,
hem de tek geçişli birleşik analizörü (`tam`) sertleştirilmiş doğrulama ve
olay-döngüsünü kilitlemeyen threadpool eşzamanlılığıyla sunar:
  - dosya boyutu limiti (HTTP 413)
  - izinli uzantı, MIME ve magic-byte doğrulaması (HTTP 415)
  - ortam değişkeniyle yapılandırılabilir CORS
  - Windows ve Linux'ta garantili geçici dosya temizliği
  - istek bazlı izole ısı haritası (çapraz istek sızıntısı yok)
  - `run_in_threadpool` + `asyncio.Semaphore` eşzamanlılık sınırı
  - isteğe bağlı sürümlü kalibrasyon profili (thresholds.json) ve /demo sunumu
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from pad.base import kayitli_kanallar
from pad.channels import DEEPFAKE_SIRA, VARSAYILAN_SIRA
from pad.deepfake import KATMANLAR, DeepfakeSuzgeci
from pad.engine import PadEngine
from pad.heatmap import kapla
from pad.io_utils import (
    GORUNTU_UZANTILARI,
    VIDEO_UZANTILARI,
    baglam_bytes,
    baglam_olustur,
    png_base64,
)
from pad.types import MODEL_VERSION, TOOL_NAME
from pad.unified import UnifiedAnalyzer

DEFAULT_MAX_IMAGE_BYTES = 15 * 1024 * 1024
DEFAULT_MAX_VIDEO_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_BASE64_BYTES = 15 * 1024 * 1024
DEFAULT_MAX_CONCURRENT = 4
DEFAULT_CORS_ORIGINS = [
    "http://127.0.0.1:8770",
    "http://localhost:8770",
    "http://127.0.0.1:8010",
    "http://localhost:8010",
]

GORUNTU_MIMELERI = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/x-ms-bmp",
    "image/webp",
    "image/tiff",
}
VIDEO_MIMELERI = {
    "video/mp4",
    "video/x-msvideo",
    "video/avi",
    "video/quicktime",
    "video/x-matroska",
    "video/webm",
    "video/x-m4v",
}
GENEL_MIMELER = {"", "application/octet-stream"}

_OKUNACAK_PARCA = 1024 * 1024  # 1 MiB


def _env_int(ad: str, varsayilan: int) -> int:
    ham = os.environ.get(ad)
    if ham is None or not ham.strip():
        return varsayilan
    deger = int(ham.strip())
    if deger <= 0:
        raise ValueError(f"{ad} pozitif olmalı: {deger}")
    return deger


def _env_bool(ad: str, varsayilan: bool = False) -> bool:
    ham = os.environ.get(ad)
    if ham is None:
        return varsayilan
    return ham.strip().lower() in {"1", "true", "yes", "evet", "on"}


def _env_cors() -> list[str]:
    ham = os.environ.get("PAD_CORS_ORIGINS")
    if ham is None or not ham.strip():
        return list(DEFAULT_CORS_ORIGINS)
    if ham.strip() == "*":
        return ["*"]
    return [parca.strip() for parca in ham.split(",") if parca.strip()]


@dataclass
class ServiceConfig:
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    max_video_bytes: int = DEFAULT_MAX_VIDEO_BYTES
    max_base64_bytes: int = DEFAULT_MAX_BASE64_BYTES
    max_concurrent: int = DEFAULT_MAX_CONCURRENT
    cors_origins: list[str] = field(default_factory=lambda: list(DEFAULT_CORS_ORIGINS))
    calibration_profile: str | None = None
    serve_demo: bool = False

    @classmethod
    def from_env(cls) -> ServiceConfig:
        profil = os.environ.get("PAD_CALIBRATION_PROFILE")
        profil = profil.strip() if profil and profil.strip() else None
        return cls(
            max_image_bytes=_env_int("PAD_MAX_IMAGE_BYTES", DEFAULT_MAX_IMAGE_BYTES),
            max_video_bytes=_env_int("PAD_MAX_VIDEO_BYTES", DEFAULT_MAX_VIDEO_BYTES),
            max_base64_bytes=_env_int("PAD_MAX_BASE64_BYTES", DEFAULT_MAX_BASE64_BYTES),
            max_concurrent=_env_int("PAD_MAX_CONCURRENT", DEFAULT_MAX_CONCURRENT),
            cors_origins=_env_cors(),
            calibration_profile=profil,
            serve_demo=_env_bool("PAD_SERVE_DEMO", False),
        )


class Base64Girdi(BaseModel):
    base64: str
    dosya_adi: str = "yukleme.png"
    isi_haritasi: bool = False


class ModBase64Girdi(Base64Girdi):
    mod: Literal["pad", "deepfake", "tam"] = "deepfake"


def _imza_dogrula(veri: bytes, video_mu: bool) -> bool:
    if len(veri) < 4:
        return False
    if video_mu:
        if len(veri) >= 8 and veri[4:8] == b"ftyp":  # MP4 / MOV / M4V
            return True
        if len(veri) >= 12 and veri[:4] == b"RIFF" and veri[8:12] == b"AVI ":
            return True
        if veri.startswith(b"\x1a\x45\xdf\xa3"):  # MKV / WEBM
            return True
        return False
    if veri.startswith(b"\xff\xd8\xff"):  # JPEG
        return True
    if veri.startswith(b"\x89PNG\r\n\x1a\n"):  # PNG
        return True
    if veri.startswith(b"BM"):  # BMP
        return True
    if len(veri) >= 12 and veri[:4] == b"RIFF" and veri[8:12] == b"WEBP":
        return True
    if veri.startswith((b"II*\x00", b"MM\x00*")):  # TIFF
        return True
    return False


def _tur_ve_mime_dogrula(dosya_adi: str, content_type: str | None) -> tuple[str, bool]:
    uzanti = os.path.splitext(dosya_adi or "")[1].lower()
    if uzanti in VIDEO_UZANTILARI:
        video_mu = True
        izinli_mime = VIDEO_MIMELERI
    elif uzanti in GORUNTU_UZANTILARI:
        video_mu = False
        izinli_mime = GORUNTU_MIMELERI
    else:
        raise HTTPException(
            status_code=415,
            detail=f"desteklenmeyen dosya uzantısı: {uzanti or '(yok)'}",
        )
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    if mime not in izinli_mime and mime not in GENEL_MIMELER:
        raise HTTPException(
            status_code=415,
            detail=f"desteklenmeyen veya uyumsuz MIME türü: {mime}",
        )
    return uzanti, video_mu


async def _sinirli_oku(dosya: UploadFile, limit: int) -> bytes:
    parcalar: list[bytes] = []
    toplam = 0
    while True:
        parca = await dosya.read(_OKUNACAK_PARCA)
        if not parca:
            break
        toplam += len(parca)
        if toplam > limit:
            raise HTTPException(
                status_code=413,
                detail=f"dosya boyutu sınırı aşıldı (en fazla {limit} bayt)",
            )
        parcalar.append(parca)
    veri = b"".join(parcalar)
    if not veri:
        raise HTTPException(status_code=400, detail="boş dosya gönderildi")
    return veri


def _base64_coz(metin: str, limit: int) -> bytes:
    temiz = (metin or "").strip()
    if not temiz:
        raise HTTPException(status_code=400, detail="boş base64 verisi")
    if temiz.startswith("data:") and "," in temiz:
        temiz = temiz.split(",", 1)[1].strip()
    sikisik = "".join(temiz.split())
    en_fazla_kodlu = ((limit + 2) // 3) * 4 + 4
    if len(sikisik) > en_fazla_kodlu:
        raise HTTPException(
            status_code=413,
            detail=f"base64 boyutu sınırı aşıldı (en fazla {limit} bayt)",
        )
    try:
        ham = base64.b64decode(sikisik, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"base64 çözülemedi: {exc}") from exc
    if not ham:
        raise HTTPException(status_code=400, detail="boş görüntü verisi")
    if len(ham) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"görüntü boyutu sınırı aşıldı (en fazla {limit} bayt)",
        )
    if not _imza_dogrula(ham, video_mu=False):
        raise HTTPException(
            status_code=415,
            detail="desteklenmeyen veya geçersiz görüntü biçimi (magic-byte uyuşmazlığı)",
        )
    return ham


@contextmanager
def _gecici_dosya(veri: bytes, uzanti: str) -> Iterator[str]:
    """Windows'ta cv2.VideoCapture ve unlink çakışmasını önlemek için dosyayı kapatıp sunar."""
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=uzanti)
    yol = tf.name
    try:
        tf.write(veri)
        tf.flush()
        tf.close()
        yield yol
    finally:
        if not tf.closed:
            tf.close()
        try:
            os.unlink(yol)
        except OSError:
            pass


def create_app(config: ServiceConfig | None = None) -> FastAPI:
    cfg = config or ServiceConfig.from_env()
    fast_app = FastAPI(
        title="PAD Engine",
        version=MODEL_VERSION,
        description="Modelsiz Sunum Saldırısı (PAD), 5 Katmanlı Deepfake Süzgeci ve Tek Geçişli Birleşik Analiz",
    )
    fast_app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    fast_app.state.config = cfg
    fast_app.state.motor = None
    fast_app.state.suzgec = None
    fast_app.state.birlesik = None
    fast_app.state.semaphores = {}

    def _semaphore_al() -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        sem = fast_app.state.semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(max(1, cfg.max_concurrent))
            fast_app.state.semaphores[loop] = sem
        return sem

    def get_motor() -> PadEngine:
        if fast_app.state.motor is None:
            fast_app.state.motor = PadEngine(profil=cfg.calibration_profile, paralel=False)
        return fast_app.state.motor

    def get_suzgec() -> DeepfakeSuzgeci:
        if fast_app.state.suzgec is None:
            fast_app.state.suzgec = DeepfakeSuzgeci(profil=cfg.calibration_profile, paralel=False)
        return fast_app.state.suzgec

    def get_birlesik() -> UnifiedAnalyzer:
        if fast_app.state.birlesik is None:
            fast_app.state.birlesik = UnifiedAnalyzer(profil=cfg.calibration_profile, paralel=True)
        return fast_app.state.birlesik

    def _pad_calistir(ctx, isi_iste: bool) -> dict:
        rapor = get_motor().calistir(ctx)
        cikti = rapor.to_contract()
        if isi_iste and rapor.heatmap_array is not None:
            cikti["isi_haritasi_png_base64"] = png_base64(
                kapla(ctx.primary.bgr, rapor.heatmap_array, alpha=0.55)
            )
        return cikti

    def _suzgec_calistir(ctx, isi_iste: bool) -> dict:
        rapor = get_suzgec().calistir(ctx)
        cikti = rapor.to_contract()
        if isi_iste and rapor.pad.heatmap_array is not None:
            cikti["isi_haritasi_png_base64"] = png_base64(
                kapla(ctx.primary.bgr, rapor.pad.heatmap_array, alpha=0.55)
            )
        return cikti

    def _birlesik_calistir(ctx, isi_iste: bool) -> dict:
        rapor = get_birlesik().calistir(ctx)
        cikti = rapor.to_contract()
        if isi_iste and rapor.heatmap_array is not None:
            cikti["isi_haritasi_png_base64"] = png_base64(
                kapla(ctx.primary.bgr, rapor.heatmap_array, alpha=0.55)
            )
        return cikti

    def _calistirici_sec(mod: str):
        if mod == "deepfake":
            return _suzgec_calistir
        if mod == "tam":
            return _birlesik_calistir
        return _pad_calistir

    async def _calistir_guvenli(fn, ctx, isi_iste: bool) -> dict:
        async with _semaphore_al():
            return await run_in_threadpool(fn, ctx, isi_iste)

    async def _multipart_isle(dosya: UploadFile, mod: str, isi_haritasi: bool) -> dict:
        ad = dosya.filename or "yukleme.png"
        uzanti, video_mu = _tur_ve_mime_dogrula(ad, dosya.content_type)
        limit = cfg.max_video_bytes if video_mu else cfg.max_image_bytes
        veri = await _sinirli_oku(dosya, limit)
        if not _imza_dogrula(veri, video_mu=video_mu):
            raise HTTPException(
                status_code=415,
                detail="dosya içeriği beyan edilen görüntü/video türüyle uyuşmuyor",
            )
        calistirici = _calistirici_sec(mod)
        if video_mu:
            with _gecici_dosya(veri, uzanti) as gecici:
                try:
                    ctx = await run_in_threadpool(baglam_olustur, gecici)
                except (ValueError, FileNotFoundError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                return await _calistir_guvenli(calistirici, ctx, isi_haritasi)
        try:
            ctx = await run_in_threadpool(baglam_bytes, veri, ad)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return await _calistir_guvenli(calistirici, ctx, isi_haritasi)

    async def _base64_isle(girdi: Base64Girdi, mod: str) -> dict:
        ham = _base64_coz(girdi.base64, cfg.max_base64_bytes)
        try:
            ctx = await run_in_threadpool(baglam_bytes, ham, girdi.dosya_adi)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return await _calistir_guvenli(_calistirici_sec(mod), ctx, girdi.isi_haritasi)

    @fast_app.get("/saglik")
    def saglik():
        return {
            "durum": "ayakta",
            "arac": TOOL_NAME,
            "model_surumu": MODEL_VERSION,
            "model_kullanildi": False,
            "modlar": ["pad", "deepfake", "tam"],
            "kanallar": kayitli_kanallar(),
            "pad_kanallari": list(VARSAYILAN_SIRA),
            "deepfake_kanallari": list(DEEPFAKE_SIRA),
            "deepfake_katmanlari": [
                {"ad": k.ad, "baslik": k.baslik, "kanallar": list(k.kanallar)}
                for k in KATMANLAR
            ],
            "limitler": {
                "max_image_bytes": cfg.max_image_bytes,
                "max_video_bytes": cfg.max_video_bytes,
                "max_base64_bytes": cfg.max_base64_bytes,
                "max_concurrent": cfg.max_concurrent,
            },
            "kalibrasyon_profili": cfg.calibration_profile,
        }

    @fast_app.get("/sozlesme")
    def sozlesme():
        """Tüketici orkestratör için ortak uzman araç sözleşmesi (örnek)."""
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
            "deepfake_eki": {
                "suzgec": {
                    "tur": "matematiksel_deepfake_suzgeci",
                    "model_kullanildi": False,
                    "takilan_katman_sayisi": "int",
                    "olculen_katman_sayisi": "int",
                    "katmanlar": ["5 katman dökümü"],
                }
            },
        }

    @fast_app.post("/analiz")
    async def analiz(dosya: UploadFile = File(...), isi_haritasi: bool = False):
        """Multipart dosya (görüntü veya video) ile PAD analizi."""
        return await _multipart_isle(dosya, mod="pad", isi_haritasi=isi_haritasi)

    @fast_app.post("/analiz_base64")
    async def analiz_base64(girdi: Base64Girdi):
        """JSON gövdesinde base64 kodlu görüntü ile PAD analizi."""
        return await _base64_isle(girdi, mod="pad")

    @fast_app.post("/deepfake")
    async def deepfake(dosya: UploadFile = File(...), isi_haritasi: bool = False):
        """Multipart dosya (görüntü veya video) ile 5 katmanlı deepfake süzgeci."""
        return await _multipart_isle(dosya, mod="deepfake", isi_haritasi=isi_haritasi)

    @fast_app.post("/deepfake_base64")
    async def deepfake_base64(girdi: Base64Girdi):
        """JSON gövdesinde base64 kodlu görüntü ile 5 katmanlı deepfake süzgeci."""
        return await _base64_isle(girdi, mod="deepfake")

    @fast_app.post("/tam_analiz")
    async def tam_analiz(dosya: UploadFile = File(...), isi_haritasi: bool = False):
        """Tek geçişte PAD + 5 katmanlı Deepfake (15 benzersiz kanal)."""
        return await _multipart_isle(dosya, mod="tam", isi_haritasi=isi_haritasi)

    @fast_app.post("/tam_analiz_base64")
    async def tam_analiz_base64(girdi: Base64Girdi):
        """Base64 görüntü için tek geçişte PAD + 5 katmanlı Deepfake (15 benzersiz kanal)."""
        return await _base64_isle(girdi, mod="tam")

    @fast_app.post("/incele")
    async def incele(
        dosya: UploadFile = File(...),
        mod: Literal["pad", "deepfake", "tam"] = Query("deepfake"),
        isi_haritasi: bool = False,
    ):
        """Birleşik analiz ucu: `mod=pad`, `mod=deepfake` veya `mod=tam`."""
        return await _multipart_isle(dosya, mod=mod, isi_haritasi=isi_haritasi)

    @fast_app.post("/incele_base64")
    async def incele_base64(girdi: ModBase64Girdi):
        """Birleşik base64 analiz ucu: `mod=pad`, `mod=deepfake` veya `mod=tam`."""
        return await _base64_isle(girdi, mod=girdi.mod)

    if cfg.serve_demo:
        demo_dizin = Path(__file__).resolve().parents[1] / "demo" / "web"
        if demo_dizin.exists():
            fast_app.mount("/demo", StaticFiles(directory=str(demo_dizin), html=True), name="demo")

    return fast_app


app = create_app()
