"""FastAPI REST servisi smoke testleri."""

from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from service.app import app


def test_health_and_contract():
    client = TestClient(app)
    r_saglik = client.get("/saglik")
    assert r_saglik.status_code == 200
    s = r_saglik.json()
    assert s["durum"] == "ayakta"
    assert s["model_kullanildi"] is False
    assert len(s["kanallar"]) == 15
    assert len(s["deepfake_katmanlari"]) == 5

    r_sozlesme = client.get("/sozlesme")
    assert r_sozlesme.status_code == 200
    assert "ornek" in r_sozlesme.json()


def test_analiz_and_deepfake_endpoints(png_bytes_replay, png_bytes_clean):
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


def test_invalid_base64_returns_400():
    client = TestClient(app)
    r = client.post("/analiz_base64", json={"base64": "!!!gecersiz!!!"})
    assert r.status_code == 400
    rd = client.post("/deepfake_base64", json={"base64": "!!!gecersiz!!!"})
    assert rd.status_code == 400
