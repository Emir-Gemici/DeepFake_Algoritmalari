"""FastAPI REST servisi, güvenlik denetimleri, CORS ve demo testleri."""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from service.app import ServiceConfig, _gecici_dosya, app, create_app


def test_health_and_contract():
    client = TestClient(app)
    r_saglik = client.get("/saglik")
    assert r_saglik.status_code == 200
    s = r_saglik.json()
    assert s["durum"] == "ayakta"
    assert s["model_kullanildi"] is False
    assert s["modlar"] == ["pad", "deepfake", "tam"]
    assert len(s["kanallar"]) == 15
    assert len(s["deepfake_katmanlari"]) == 5
    assert "limitler" in s

    r_sozlesme = client.get("/sozlesme")
    assert r_sozlesme.status_code == 200
    assert "ornek" in r_sozlesme.json()
    assert "deepfake_eki" in r_sozlesme.json()


def test_analiz_deepfake_and_unified_endpoints(png_bytes_replay, png_bytes_clean):
    client = TestClient(app)
    b64 = base64.b64encode(png_bytes_replay).decode("ascii")

    r_b64 = client.post(
        "/analiz_base64", json={"base64": b64, "dosya_adi": "s.png", "isi_haritasi": True}
    )
    assert r_b64.status_code == 200
    j = r_b64.json()
    assert "isi_haritasi_png_base64" in j
    assert 0.0 <= j["risk_skoru"] <= 100.0

    r_file = client.post("/analiz", files={"dosya": ("s.png", png_bytes_replay, "image/png")})
    assert r_file.status_code == 200
    assert r_file.json()["arac"] == "pad-engine"

    b64_clean = base64.b64encode(png_bytes_clean).decode("ascii")
    r_df_b64 = client.post(
        "/deepfake_base64",
        json={"base64": b64_clean, "dosya_adi": "c.png", "isi_haritasi": True},
    )
    assert r_df_b64.status_code == 200
    jd = r_df_b64.json()
    assert jd["suzgec"]["model_kullanildi"] is False
    assert "isi_haritasi_png_base64" in jd

    r_df_file = client.post("/deepfake", files={"dosya": ("c.png", png_bytes_clean, "image/png")})
    assert r_df_file.status_code == 200
    assert len(r_df_file.json()["suzgec"]["katmanlar"]) == 5

    # Birleşik uçlar
    r_inc_pad = client.post(
        "/incele?mod=pad", files={"dosya": ("s.png", png_bytes_replay, "image/png")}
    )
    assert r_inc_pad.status_code == 200
    assert "suzgec" not in r_inc_pad.json()

    r_inc_df = client.post(
        "/incele_base64",
        json={"base64": b64_clean, "dosya_adi": "c.png", "mod": "deepfake"},
    )
    assert r_inc_df.status_code == 200
    assert r_inc_df.json()["suzgec"]["model_kullanildi"] is False


def test_security_limits_mime_extension_and_magic(png_bytes_clean):
    small_app = create_app(ServiceConfig(max_image_bytes=64, max_base64_bytes=64))
    client = TestClient(small_app)

    # Boyut sınırı (413)
    assert (
        client.post("/analiz", files={"dosya": ("big.png", png_bytes_clean, "image/png")}).status_code
        == 413
    )
    big_b64 = base64.b64encode(png_bytes_clean).decode("ascii")
    assert client.post("/deepfake_base64", json={"base64": big_b64}).status_code == 413

    # Boş dosya (400)
    assert client.post("/analiz", files={"dosya": ("bos.png", b"", "image/png")}).status_code == 400

    # Geçersiz uzantı / MIME / magic-byte (415)
    assert (
        client.post("/analiz", files={"dosya": ("evil.txt", b"hello", "text/plain")}).status_code
        == 415
    )
    assert (
        client.post("/analiz", files={"dosya": ("bad.png", b"notpng", "text/plain")}).status_code
        == 415
    )
    assert (
        client.post("/analiz", files={"dosya": ("fake.png", b"not a real png!", "image/png")}).status_code
        == 415
    )
    # Geçersiz base64 (400)
    assert client.post("/analiz_base64", json={"base64": "!!!gecersiz!!!"}).status_code == 400
    assert client.post("/deepfake_base64", json={"base64": "!!!gecersiz!!!"}).status_code == 400


def test_cors_and_temp_file_cleanup():
    cors_app = create_app(
        ServiceConfig(cors_origins=["https://allowed.example"], serve_demo=True)
    )
    client = TestClient(cors_app)

    r_ok = client.get("/saglik", headers={"Origin": "https://allowed.example"})
    assert r_ok.headers.get("access-control-allow-origin") == "https://allowed.example"

    r_block = client.get("/saglik", headers={"Origin": "https://evil.example"})
    assert r_block.headers.get("access-control-allow-origin") is None

    # Demo statik sunumu
    r_demo = client.get("/demo/")
    assert r_demo.status_code == 200
    assert "seg-mod" in r_demo.text
    assert "motor.isiResmi" in r_demo.text

    # Geçici dosya temizliği garantisi
    created_path: list[str] = []
    try:
        with _gecici_dosya(b"\x00\x00\x00\x18ftypmp42", ".mp4") as p:
            created_path.append(p)
            assert Path(p).exists()
            raise RuntimeError("simüle hata")
    except RuntimeError:
        pass
    assert created_path and not Path(created_path[0]).exists()

    # Bozuk video yüklendiğinde artık dosya kalmamalı
    before = set(Path(tempfile.gettempdir()).glob("*.mp4"))
    r_vid = client.post(
        "/deepfake",
        files={"dosya": ("bozuk.mp4", b"\x00\x00\x00\x18ftypmp42corrupt", "video/mp4")},
    )
    assert r_vid.status_code == 400
    after = set(Path(tempfile.gettempdir()).glob("*.mp4"))
    assert after == before
