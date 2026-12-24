"""v1.4.0 özellik testleri: paralellik, tek geçiş, HTML rapor/XSS, toplu tarama, eşzamanlı API, video takibi."""

from __future__ import annotations

import base64
import csv
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import pytest
from fastapi.testclient import TestClient

from pad import cli
from pad.base import BaseChannel
from pad.batch import klasor_tara
from pad.deepfake import DeepfakeSuzgeci
from pad.engine import PadEngine
from pad.io_utils import baglam_olustur
from pad.report_html import html_rapor_uret, html_rapor_yaz
from pad.types import MODEL_VERSION
from pad.unified import UnifiedAnalyzer
from service.app import ServiceConfig, create_app


def test_parallel_execution_is_bit_for_bit_identical(pad_replay_ctx, face_swap_ctx):
    p_seq = PadEngine(paralel=False).calistir(pad_replay_ctx)
    p_par = PadEngine(paralel=True, max_workers=4).calistir(pad_replay_ctx)
    assert p_seq.risk_score == p_par.risk_score
    assert p_seq.confidence == p_par.confidence
    assert p_seq.decision == p_par.decision
    assert [(c.name, c.attack_score, c.confidence) for c in p_seq.channels] == [
        (c.name, c.attack_score, c.confidence) for c in p_par.channels
    ]

    d_seq = DeepfakeSuzgeci(paralel=False).calistir(face_swap_ctx)
    d_par = DeepfakeSuzgeci(paralel=True, max_workers=4).calistir(face_swap_ctx)
    assert d_seq.risk == d_par.risk
    assert d_seq.karar == d_par.karar
    assert [(c.name, c.attack_score, c.confidence) for c in d_seq.pad.channels] == [
        (c.name, c.attack_score, c.confidence) for c in d_par.pad.channels
    ]


def test_unified_analyzer_single_pass_parity_and_no_duplicates(face_swap_ctx, monkeypatch):
    calls: list[str] = []
    orig_analyze = BaseChannel.analyze

    def counting_analyze(self, ctx):
        calls.append(self.name)
        return orig_analyze(self, ctx)

    monkeypatch.setattr(BaseChannel, "analyze", counting_analyze)

    unified = UnifiedAnalyzer(paralel=True, max_workers=4)
    u_rapor = unified.calistir(face_swap_ctx)
    assert len(calls) == 15
    assert len(set(calls)) == 15
    assert u_rapor.benzersiz_kanal_sayisi == 15

    # PAD kanal metrikleri deepfake'in taban_ustu_katki anahtarıyla kirlenmemeli
    for c in u_rapor.pad.channels:
        assert "taban_ustu_katki" not in c.metrics
    # Deepfake kanal metrikleri taban düzeltmesini içermeli
    assert all("taban_ustu_katki" in c.metrics for c in u_rapor.deepfake.pad.channels)

    monkeypatch.setattr(BaseChannel, "analyze", orig_analyze)
    standalone_pad = PadEngine(paralel=False).calistir(face_swap_ctx)
    standalone_df = DeepfakeSuzgeci(paralel=False).calistir(face_swap_ctx)
    assert u_rapor.pad.risk_score == pytest.approx(standalone_pad.risk_score, abs=1e-9)
    assert u_rapor.deepfake.risk == pytest.approx(standalone_df.risk, abs=1e-9)
    assert u_rapor.pad.decision == standalone_pad.decision
    assert u_rapor.deepfake.karar == standalone_df.karar

    sozlesme = u_rapor.to_contract()
    assert sozlesme["model_kullanildi"] is False
    assert sozlesme["birlesik"]["ortak_kanal_tekrari_onlendi"] is True
    assert sozlesme["birlesik"]["benzersiz_kanal_sayisi"] == 15


def test_html_report_generation_and_xss_escape(tmp_path, face_swap_ctx, face_swap_image):
    xss_name = '<script>alert("xss")</script>.png'
    face_swap_ctx_copy = type(face_swap_ctx)(
        frames=face_swap_ctx.frames,
        fps=face_swap_ctx.fps,
        kaynak=xss_name,
        meta=dict(face_swap_ctx.meta),
    )
    u_rapor = UnifiedAnalyzer(paralel=True).calistir(face_swap_ctx_copy)
    html_str = html_rapor_uret(
        u_rapor,
        bgr=face_swap_image,
        sha256="a" * 64,
        profil_adi="test_profil.json",
    )
    assert "<!doctype html>" in html_str.lower()
    assert "data:image/png;base64," in html_str
    assert "wipe-slider" in html_str
    assert "a" * 64 in html_str
    assert '<script>alert("xss")</script>' not in html_str
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_str

    # PAD ve Deepfake raporları için de dosya yazımını doğrula
    out_pad = html_rapor_yaz(u_rapor.pad, tmp_path / "pad.html", bgr=face_swap_image)
    out_df = html_rapor_yaz(u_rapor.deepfake, tmp_path / "df.html", bgr=face_swap_image)
    assert out_pad.exists() and out_df.exists()


def test_batch_scanner_resilience_and_cli_tam(tmp_path, camera_clean_image, pad_replay_image, face_swap_image):
    d = tmp_path / "scan"
    d.mkdir()
    cv2.imwrite(str(d / "01_clean.png"), camera_clean_image)
    cv2.imwrite(str(d / "02_replay.png"), pad_replay_image)
    cv2.imwrite(str(d / "03_swap.png"), face_swap_image)
    (d / "04_corrupt.png").write_bytes(b"not a valid image")

    jsonl_path = tmp_path / "out.jsonl"
    csv_path = tmp_path / "out.csv"
    ozet = klasor_tara(
        d,
        mod="tam",
        jsonl_yolu=jsonl_path,
        csv_yolu=csv_path,
        paralel=2,
    )
    assert ozet.toplam == 4
    assert ozet.basarili == 3
    assert ozet.hatali == 1
    assert [r.dosya.split("\\")[-1].split("/")[-1] for r in ozet.sonuclar] == [
        "01_clean.png",
        "02_replay.png",
        "03_swap.png",
        "04_corrupt.png",
    ]
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    parsed = [json.loads(ln) for ln in lines]
    assert parsed[3]["durum"] == "hata"
    assert len(parsed[0]["sha256"]) == 64

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4

    # CLI tam + --html ve tara smoke
    html_out = tmp_path / "tam.html"
    rc = cli.main(["--renksiz", "tam", str(d / "03_swap.png"), "--html", str(html_out), "--paralel"])
    assert rc in (0, 2, 3)
    assert html_out.exists()
    assert cli.main(["--renksiz", "tara", str(d), "--mod", "deepfake", "--paralel", "2"]) == 0


def test_api_tam_analiz_and_concurrent_requests(png_bytes_clean, png_bytes_replay):
    client = TestClient(create_app(ServiceConfig(serve_demo=True, max_concurrent=2)))
    s = client.get("/saglik").json()
    assert s["model_surumu"] == MODEL_VERSION
    assert "tam" in s["modlar"]
    assert s["limitler"]["max_concurrent"] == 2

    demo = client.get("/demo/")
    assert demo.status_code == 200
    assert "/tam_analiz_base64" in demo.text

    b64_clean = base64.b64encode(png_bytes_clean).decode("ascii")
    b64_replay = base64.b64encode(png_bytes_replay).decode("ascii")

    r_tam = client.post(
        "/tam_analiz_base64",
        json={"base64": b64_replay, "dosya_adi": "r.png", "isi_haritasi": True},
    )
    assert r_tam.status_code == 200
    jt = r_tam.json()
    assert jt["birlesik"]["benzersiz_kanal_sayisi"] == 15
    assert "isi_haritasi_png_base64" in jt

    r_tam_mp = client.post(
        "/tam_analiz", files={"dosya": ("c.png", png_bytes_clean, "image/png")}
    )
    assert r_tam_mp.status_code == 200

    # Eşzamanlı isteklerde hata veya sonuç karışması olmamalı
    payloads = [b64_clean, b64_replay, b64_clean, b64_replay]

    def call_one(b64_img: str):
        r = client.post(
            "/tam_analiz_base64",
            json={"base64": b64_img, "dosya_adi": "x.png", "isi_haritasi": True},
        )
        assert r.status_code == 200
        return r.json()["birlesik"]["risk_skoru"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        risks = list(pool.map(call_one, payloads))
    assert risks[0] == risks[2]
    assert risks[1] == risks[3]
    assert risks[1] > risks[0]


def test_video_periodic_face_redetection_and_sha256(tmp_path, camera_clean_image):
    h, w = camera_clean_image.shape[:2]
    vid_path = tmp_path / "kisa.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (w, h))
    assert writer.isOpened()
    for _ in range(18):
        writer.write(camera_clean_image)
    writer.release()

    ctx = baglam_olustur(str(vid_path), max_kare=18, yuz_yenile_adim=5)
    assert len(ctx.frames) == 18
    assert ctx.meta["tur"] == "video"
    assert len(ctx.meta["sha256"]) == 64
