"""Kalibrasyon profili (thresholds.json) ve gerçek/sentetik veri seti adaptör testleri."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pad.calibration import CalibrationProfile, kalibrasyon_kaydet, kalibrasyon_yukle
from pad.deepfake import TEMIZ_TABAN, DeepfakeSuzgeci
from pad.engine import PadEngine
from pad.types import KARAR_KABUL, KARAR_RED
from tools import evaluate_deepfake, kalibre_deepfake
from tools.datasets import veri_kumesi_yukle


def _save_img(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img)
    assert ok


def test_calibration_profile_roundtrip_and_validation(tmp_path):
    profil = CalibrationProfile.default()
    profil.data_source = "gercek"
    profil.dataset_name = "test_set"
    profil.deepfake.threshold_suspicious = 30.0
    profil.deepfake.threshold_high_risk = 65.0
    yol = tmp_path / "thresholds.json"
    kalibrasyon_kaydet(profil, yol)

    loaded = kalibrasyon_yukle(yol)
    assert loaded.data_source == "gercek"
    assert loaded.deepfake.threshold_suspicious == 30.0
    assert loaded.deepfake.threshold_high_risk == 65.0

    # Doğrulama hataları
    bad = profil.to_dict()
    bad["schema_version"] = "9.9"
    with pytest.raises(ValueError):
        CalibrationProfile.from_dict(bad)

    bad2 = profil.to_dict()
    bad2["deepfake"]["clean_baseline"]["wavelet"] = 0.99
    with pytest.raises(ValueError):
        CalibrationProfile.from_dict(bad2)

    bad3 = profil.to_dict()
    bad3["deepfake"]["threshold_suspicious"] = 70.0
    bad3["deepfake"]["threshold_high_risk"] = 60.0
    with pytest.raises(ValueError):
        CalibrationProfile.from_dict(bad3)

    bad4 = profil.to_dict()
    bad4["pad"]["weights"]["moire"] = -1.0
    with pytest.raises(ValueError):
        CalibrationProfile.from_dict(bad4)


def test_engines_load_profile_without_mutating_globals(tmp_path, camera_clean_ctx, pad_replay_ctx):
    orig_wavelet_taban = TEMIZ_TABAN["wavelet"]
    profil = CalibrationProfile.default()
    profil.deepfake.clean_baseline["wavelet"] = 0.90
    profil.deepfake.threshold_suspicious = 80.0
    profil.deepfake.threshold_high_risk = 95.0
    profil.pad.threshold_suspicious = 1.0
    profil.pad.threshold_high_risk = 2.0
    yol = tmp_path / "ozel_thresholds.json"
    kalibrasyon_kaydet(profil, yol)

    suzgec = DeepfakeSuzgeci(profil=yol)
    r_df = suzgec.calistir(camera_clean_ctx)
    assert r_df.karar == KARAR_KABUL
    assert TEMIZ_TABAN["wavelet"] == orig_wavelet_taban  # global değişmedi

    motor = PadEngine(profil=yol)
    r_pad = motor.calistir(pad_replay_ctx)
    assert r_pad.decision == KARAR_RED


def test_dataset_adapters(tmp_path, camera_clean_image, face_swap_image):
    # 1) Türkçe CSV
    tr_dir = tmp_path / "eval_deepfake_tr"
    _save_img(tr_dir / "gercek" / "g1.png", camera_clean_image)
    _save_img(tr_dir / "sahte" / "s1.png", face_swap_image)
    with (tr_dir / "etiketler.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "etiket", "alt_tur"])
        w.writerow(["gercek/g1.png", "gercek", "gercek"])
        w.writerow(["sahte/s1.png", "sahte", "yuz_degistirme"])
    k_tr = veri_kumesi_yukle(set_yolu=tr_dir, format="auto")
    assert k_tr.veri_kaynagi == "sentetik"
    assert len(k_tr.ornekler) == 2

    # 2) İngilizce CSV
    en_csv = tmp_path / "manifest.csv"
    with en_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "method", "data_source"])
        w.writerow([str(tr_dir / "gercek" / "g1.png"), "real", "orig", "real"])
        w.writerow([str(tr_dir / "sahte" / "s1.png"), "fake", "swap", "real"])
    k_en = veri_kumesi_yukle(csv_yolu=en_csv)
    assert k_en.veri_kaynagi == "gercek"
    assert {o.etiket for o in k_en.ornekler} == {0, 1}

    # 3) FaceForensics++
    ff = tmp_path / "ffpp"
    _save_img(ff / "original_sequences" / "youtube" / "c23" / "001.png", camera_clean_image)
    _save_img(ff / "manipulated_sequences" / "Deepfakes" / "c23" / "001.png", face_swap_image)
    k_ff = veri_kumesi_yukle(set_yolu=ff, format="auto")
    assert k_ff.format == "faceforensics"
    assert k_ff.veri_kaynagi == "gercek"
    assert any(o.etiket == 1 and o.alt_tur == "Deepfakes" for o in k_ff.ornekler)

    # 4) Celeb-DF (List_of_testing_videos.txt: 1=gerçek, 0=sahte kuralı)
    cdf = tmp_path / "celebdf"
    _save_img(cdf / "Celeb-real" / "id0.png", camera_clean_image)
    _save_img(cdf / "Celeb-synthesis" / "id0_id1.png", face_swap_image)
    (cdf / "List_of_testing_videos.txt").write_text(
        "1 Celeb-real/id0.png\n0 Celeb-synthesis/id0_id1.png\n", encoding="utf-8"
    )
    k_cdf = veri_kumesi_yukle(set_yolu=cdf, format="auto")
    assert k_cdf.format == "celebdf"
    assert {Path(o.yol).name: o.etiket for o in k_cdf.ornekler} == {
        "id0.png": 0,
        "id0_id1.png": 1,
    }

    # 5) GenImage
    gi = tmp_path / "genimage"
    _save_img(gi / "sdv4" / "val" / "nature" / "n1.png", camera_clean_image)
    _save_img(gi / "sdv4" / "val" / "ai" / "a1.png", face_swap_image)
    k_gi = veri_kumesi_yukle(set_yolu=gi, format="genimage")
    assert k_gi.format == "genimage"
    assert any(o.etiket == 1 and o.alt_tur == "sdv4" for o in k_gi.ornekler)

    # 6) CASIA-FASD dosya adı kuralı
    cf = tmp_path / "casia"
    _save_img(cf / "train" / "1.png", camera_clean_image)
    _save_img(cf / "train" / "7.png", face_swap_image)
    k_cf = veri_kumesi_yukle(set_yolu=cf, format="casia_fasd")
    assert {Path(o.yol).stem: o.etiket for o in k_cf.ornekler} == {"1": 0, "7": 1}


def test_end_to_end_calibration_and_evaluation(tmp_path, camera_clean_image, face_swap_image):
    ds = tmp_path / "eval_deepfake_mini"
    _save_img(ds / "gercek" / "g0.png", camera_clean_image)
    _save_img(ds / "gercek" / "g1.png", cv2.flip(camera_clean_image, 1))
    _save_img(ds / "sahte" / "s0.png", face_swap_image)
    _save_img(ds / "sahte" / "s1.png", cv2.flip(face_swap_image, 1))
    with (ds / "etiketler.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "etiket", "alt_tur"])
        w.writerow(["gercek/g0.png", "gercek", "gercek"])
        w.writerow(["gercek/g1.png", "gercek", "gercek"])
        w.writerow(["sahte/s0.png", "sahte", "yuz_degistirme"])
        w.writerow(["sahte/s1.png", "sahte", "yuz_degistirme"])

    profil_yol = tmp_path / "thresholds.json"
    rapor_dizin = tmp_path / "rapor"

    assert (
        kalibre_deepfake.main(
            [
                "--set",
                str(ds),
                "--veri-kaynagi",
                "sentetik",
                "--cikti-profil",
                str(profil_yol),
            ]
        )
        == 0
    )
    assert profil_yol.exists()

    assert (
        evaluate_deepfake.main(
            [
                "--set",
                str(ds),
                "--veri-kaynagi",
                "sentetik",
                "--profil",
                str(profil_yol),
                "--cikti",
                str(rapor_dizin),
                "--grafiksiz",
            ]
        )
        == 0
    )
    metrik = json.loads((rapor_dizin / "metrikler.json").read_text(encoding="utf-8"))
    assert metrik["veri_kaynagi"] == "sentetik"
    assert metrik["auc"] is not None and np.isfinite(metrik["auc"])
    assert metrik["eer"] is not None and np.isfinite(metrik["eer"])
    assert metrik["acer"] is not None and np.isfinite(metrik["acer"])
    assert "kanal_auc" in metrik and "katman_auc" in metrik
    assert "kanal_guven_dagilimi" in metrik and "katman_guven_dagilimi" in metrik
