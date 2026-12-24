"""PadReport.to_contract() şema kilidi ve CLI testleri."""

from __future__ import annotations

import json

import cv2

from pad import cli
from pad.deepfake import DeepfakeSuzgeci
from pad.engine import PadEngine
from pad.types import MODEL_VERSION

PAD_CONTRACT_KEYS = {
    "islem_no",
    "arac",
    "model_surumu",
    "analiz_sonucu",
    "saldiri_turu",
    "risk_skoru",
    "guven_skoru",
    "karar",
    "aciklama",
    "kanit",
    "isi_haritasi",
    "kanallar",
    "kaynak",
    "islem_suresi_ms",
    "hatalar",
    "olusturulma_zamani",
}


def test_pad_contract_schema(pad_replay_ctx):
    sozlesme = PadEngine().calistir(pad_replay_ctx).to_contract()
    assert PAD_CONTRACT_KEYS.issubset(sozlesme.keys())
    assert sozlesme["arac"] == "pad-engine"
    assert sozlesme["model_surumu"] == MODEL_VERSION
    assert 0.0 <= sozlesme["risk_skoru"] <= 100.0
    assert 0.0 <= sozlesme["guven_skoru"] <= 1.0
    assert isinstance(sozlesme["kanallar"], list) and len(sozlesme["kanallar"]) == 11


def test_deepfake_contract_schema(face_swap_ctx):
    sozlesme = DeepfakeSuzgeci().calistir(face_swap_ctx).to_contract()
    assert PAD_CONTRACT_KEYS.issubset(sozlesme.keys())
    assert "suzgec" in sozlesme
    suzgec = sozlesme["suzgec"]
    assert suzgec["model_kullanildi"] is False
    assert suzgec["tur"] == "matematiksel_deepfake_suzgeci"
    assert len(suzgec["katmanlar"]) == 5


def test_cli_kanallar_and_missing_file(tmp_path):
    assert cli.main(["--renksiz", "kanallar"]) == 0
    assert cli.main(["--renksiz", "analiz", str(tmp_path / "yok.png")]) == 1


def test_cli_analiz_and_deepfake_outputs(tmp_path, face_swap_image, pad_replay_image):
    replay_yol = tmp_path / "replay.png"
    swap_yol = tmp_path / "swap.png"
    json_pad = tmp_path / "pad.json"
    json_df = tmp_path / "df.json"
    isi_df = tmp_path / "df_isi.png"
    pano_df = tmp_path / "df_pano.png"

    cv2.imwrite(str(replay_yol), pad_replay_image)
    cv2.imwrite(str(swap_yol), face_swap_image)

    rc_pad = cli.main(["--renksiz", "analiz", str(replay_yol), "--json", str(json_pad)])
    assert rc_pad in (0, 2, 3)
    assert json_pad.exists()
    pad_data = json.loads(json_pad.read_text(encoding="utf-8"))
    assert PAD_CONTRACT_KEYS.issubset(pad_data.keys())

    rc_df = cli.main(
        [
            "--renksiz",
            "deepfake",
            str(swap_yol),
            "--json",
            str(json_df),
            "--isi",
            str(isi_df),
            "--pano",
            str(pano_df),
        ]
    )
    assert rc_df in (0, 2, 3)
    assert json_df.exists() and isi_df.exists() and pano_df.exists()
    df_data = json.loads(json_df.read_text(encoding="utf-8"))
    assert df_data["suzgec"]["model_kullanildi"] is False
