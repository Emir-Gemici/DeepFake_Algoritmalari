"""
PAD Engine komut satırı arayüzü.

    py -3 -m pad.cli analiz <dosya> [--json cikti.json] [--isi isi.png]
                                    [--pano pano.png] [--kanallar moire,doku]
                                    [--max-kare 60] [--renksiz]
    py -3 -m pad.cli deepfake <dosya> [aynı seçenekler]
    py -3 -m pad.cli kanallar

`analiz`   : sunum saldırısı (PAD) motoru — ekran replay, baskı, maske.
`deepfake` : matematiksel süzgeç — içeriğin kendisi üretilmiş/düzenlenmiş mi.
             FFT · DCT · kalıntı · wavelet · bütünlük katmanları, model yok.

Çıkış kodu: KABUL -> 0, INSAN_INCELEMESI -> 2, RED -> 3 (otomasyon için).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Windows konsolunda Türkçe/renk için UTF-8 ve VT modu
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
if os.name == "nt":
    os.system("")  # ANSI kaçış dizilerini etkinleştir

from pad.base import kayitli_kanallar
from pad.engine import PadEngine
from pad.fusion import VARSAYILAN_AGIRLIKLAR
from pad.types import KARAR_INCELE, KARAR_KABUL, KARAR_RED

CIKIS_KODU = {KARAR_KABUL: 0, KARAR_INCELE: 2, KARAR_RED: 3}


class Renk:
    def __init__(self, acik: bool):
        self.acik = acik

    def _s(self, kod, metin):
        return f"\033[{kod}m{metin}\033[0m" if self.acik else metin

    def bakir(self, m): return self._s("38;5;173", m)
    def yesil(self, m): return self._s("38;5;114", m)
    def amber(self, m): return self._s("38;5;179", m)
    def kirmizi(self, m): return self._s("38;5;203", m)
    def gri(self, m): return self._s("38;5;245", m)
    def kalin(self, m): return self._s("1", m)


def _karar_renk(renk: Renk, karar: str, metin: str) -> str:
    if karar == KARAR_KABUL:
        return renk.yesil(metin)
    if karar == KARAR_INCELE:
        return renk.amber(metin)
    return renk.kirmizi(metin)


def _risk_cubugu(risk: float, renk: Renk) -> str:
    dolu = int(round(risk / 100 * 30))
    cubuk = "█" * dolu + "░" * (30 - dolu)
    if risk < 35:
        return renk.yesil(cubuk)
    if risk < 70:
        return renk.amber(cubuk)
    return renk.kirmizi(cubuk)


def analiz_yazdir(rapor, renk: Renk) -> None:
    print()
    print(renk.bakir(renk.kalin("  PAD Engine  ·  Fraud Detection & Deepfake")))
    print(renk.gri(f"  kaynak: {rapor.kaynak}"))
    print(renk.gri(f"  işlem no: {rapor.transaction_id}"))
    print()
    print(f"  RİSK  {_risk_cubugu(rapor.risk_score, renk)}  "
          f"{renk.kalin(f'{rapor.risk_score:.0f}/100')}")
    print(f"  SONUÇ {_karar_renk(renk, rapor.decision, rapor.result)}   "
          f"KARAR {_karar_renk(renk, rapor.decision, rapor.decision)}")
    print(f"  SALDIRI TÜRÜ: {renk.kalin(rapor.attack_type)}   güven: {rapor.confidence:.2f}")
    print()
    print(renk.gri("  " + rapor.explanation))
    print()

    # kanal tablosu
    print(renk.gri("  kanal          skor  güven   süre    "))
    print(renk.gri("  " + "─" * 44))
    for c in sorted(rapor.channels, key=lambda c: -(c.attack_score * c.confidence)):
        if c.error:
            print(renk.gri(f"  {c.name:14s}  —     —      atlandı ({c.error[:22]})"))
            continue
        s = f"{c.attack_score:.2f}"
        s = renk.kirmizi(s) if c.attack_score >= 0.6 else (
            renk.amber(s) if c.attack_score >= 0.35 else renk.yesil(s))
        print(f"  {c.name:14s}  {s}  {c.confidence:.2f}   {c.elapsed_ms:5.0f}ms")
    print()
    print(renk.bakir("  Kanıtlar:"))
    for k in rapor.evidence:
        print(f"    • {k}")
    if rapor.errors:
        print()
        print(renk.gri("  uyarılar: " + "; ".join(rapor.errors)))
    print()


def suzgec_yazdir(rapor, renk: Renk) -> None:
    """Deepfake süzgecinin katman dökümlü çıktısı."""
    pad = rapor.pad
    print()
    print(renk.bakir(renk.kalin("  Deepfake Matematiksel Süzgeci")))
    print(renk.gri("  model kullanılmadı — tüm kararlar ölçüme dayalı"))
    print(renk.gri(f"  kaynak: {pad.kaynak}"))
    print(renk.gri(f"  işlem no: {pad.transaction_id}"))
    print()
    print(f"  RİSK  {_risk_cubugu(pad.risk_score, renk)}  "
          f"{renk.kalin(f'{pad.risk_score:.0f}/100')}")
    print(f"  SONUÇ {_karar_renk(renk, pad.decision, pad.result)}   "
          f"KARAR {_karar_renk(renk, pad.decision, pad.decision)}")
    print(f"  BULGU TÜRÜ: {renk.kalin(pad.attack_type)}   güven: {pad.confidence:.2f}")
    print()

    # --- süzgeç katmanları ---
    print(renk.bakir("  Süzgeç katmanları"))
    print(renk.gri("  " + "─" * 74))
    for i, k in enumerate(rapor.katmanlar, start=1):
        if not k.olculdu:
            durum = renk.gri("ölçülemedi")
            skor = renk.gri("  — ")
        elif k.takildi:
            durum = renk.kirmizi("TAKILDI")
            skor = renk.kirmizi(f"{k.skor:.2f}")
        else:
            durum = renk.yesil("geçti")
            skor = renk.yesil(f"{k.skor:.2f}")
        print(f"  {i}. {k.baslik:<32s} {skor}  güven {k.guven:.2f}  {durum}")
        print(renk.gri(f"       {k.yontem}"))
        if k.atlanan:
            print(renk.gri(f"       atlanan kanal: {', '.join(k.atlanan)}"))
    print()

    # --- kanal tablosu ---
    print(renk.gri("  kanal            skor  güven   süre"))
    print(renk.gri("  " + "─" * 46))
    for c in sorted(pad.channels, key=lambda c: -(c.attack_score * c.confidence)):
        if c.error:
            print(renk.gri(f"  {c.name:16s}  —     —      atlandı ({c.error[:24]})"))
            continue
        s = f"{c.attack_score:.2f}"
        s = renk.kirmizi(s) if c.attack_score >= 0.6 else (
            renk.amber(s) if c.attack_score >= 0.35 else renk.yesil(s))
        print(f"  {c.name:16s}  {s}  {c.confidence:.2f}   {c.elapsed_ms:5.0f}ms")
    print()
    print(renk.gri("  " + pad.explanation))
    print()
    print(renk.bakir("  Kanıtlar:"))
    for k in pad.evidence:
        print(f"    • {k}")
    if pad.errors:
        print()
        print(renk.gri("  uyarılar: " + "; ".join(pad.errors)))
    print()


def komut_kanallar(renk: Renk) -> int:
    print(renk.bakir(renk.kalin("\n  Kayıtlı analiz kanalları\n")))
    print(renk.gri(f"  {'kanal':16s} PAD   deepfake  tür       yükler"))
    print(renk.gri("  " + "─" * 62))
    from pad.base import kanal_olustur
    from pad.channels import DEEPFAKE_SIRA, VARSAYILAN_SIRA
    from pad.deepfake import DEEPFAKE_AGIRLIKLARI
    for ad in kayitli_kanallar():
        c = kanal_olustur(ad)
        tur = "video" if c.requires_video else "tek kare"
        w = VARSAYILAN_AGIRLIKLAR.get(ad, 1.0)
        dw = DEEPFAKE_AGIRLIKLARI.get(ad)
        yukler = []
        if ad in VARSAYILAN_SIRA:
            yukler.append("PAD")
        if ad in DEEPFAKE_SIRA:
            yukler.append("deepfake")
        agirlik = f"{w:.1f}" if ad in VARSAYILAN_SIRA else "  —"
        df_agirlik = f"{dw:.1f}" if dw is not None else "  —"
        print(f"  {ad:16s} {agirlik}    {df_agirlik}     {tur:9s} {'+'.join(yukler)}")
    print()
    print(renk.gri("  sütunlar: kanal · PAD ağırlığı · deepfake ağırlığı · tür · yükler"))
    print()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pad.cli", description="PAD Engine analiz aracı")
    ap.add_argument("--renksiz", action="store_true", help="ANSI renklerini kapat")
    alt = ap.add_subparsers(dest="komut", required=True)

    def _ortak(p):
        p.add_argument("dosya")
        p.add_argument("--json", dest="json_yol", default=None)
        p.add_argument("--isi", dest="isi_yol", default=None)
        p.add_argument("--pano", dest="pano_yol", default=None)
        p.add_argument("--kanallar", default=None, help="virgülle ayrılmış kanal listesi")
        p.add_argument("--profil", default=None, help="sürümlü kalibrasyon profili (thresholds.json)")
        p.add_argument("--max-kare", type=int, default=60)
        return p

    _ortak(alt.add_parser("analiz", help="sunum saldırısı (PAD) analizi"))
    _ortak(
        alt.add_parser(
            "deepfake",
            help="matematiksel deepfake süzgeci (FFT·DCT·kalıntı·wavelet·bütünlük)",
        )
    )
    alt.add_parser("kanallar", help="kayıtlı kanalları listele")
    sunucu_p = alt.add_parser("sunucu", help="FastAPI REST servisini ve demoyu tek komutla başlat")
    sunucu_p.add_argument("--host", default="127.0.0.1")
    sunucu_p.add_argument("--port", type=int, default=8010)
    sunucu_p.add_argument("--demo", dest="demo", action="store_true", default=True)
    sunucu_p.add_argument("--demo-yok", dest="demo", action="store_false")
    sunucu_p.add_argument("--profil", default=None, help="kalibrasyon profili (thresholds.json)")

    a = ap.parse_args(argv)
    renk = Renk(acik=not a.renksiz and sys.stdout.isatty())

    if a.komut == "kanallar":
        return komut_kanallar(renk)

    if a.komut == "sunucu":
        import uvicorn

        os.environ["PAD_SERVE_DEMO"] = "1" if a.demo else "0"
        if a.profil:
            os.environ["PAD_CALIBRATION_PROFILE"] = a.profil
        print(f"PAD Engine servisi: http://{a.host}:{a.port}")
        if a.demo:
            print(f"Tarayıcı demosu:    http://{a.host}:{a.port}/demo/")
        uvicorn.run("service.app:app", host=a.host, port=a.port)
        return 0

    if not os.path.exists(a.dosya):
        print(renk.kirmizi(f"HATA: dosya bulunamadı: {a.dosya}"))
        return 1

    kanallar = a.kanallar.split(",") if a.kanallar else None
    if a.komut == "deepfake":
        from pad.deepfake import DeepfakeSuzgeci
        suzgec = DeepfakeSuzgeci(kanallar=kanallar, profil=a.profil)
        suzgec_raporu = suzgec.dosya(
            a.dosya, isi_haritasi_yolu=a.isi_yol, pano_yolu=a.pano_yol, max_kare=a.max_kare
        )
        suzgec_yazdir(suzgec_raporu, renk)
        rapor = suzgec_raporu.pad
        sozlesme = suzgec_raporu.to_contract()
    else:
        motor = PadEngine(kanallar=kanallar, profil=a.profil)
        rapor = motor.analiz_et_dosya(
            a.dosya, isi_haritasi_yolu=a.isi_yol, pano_yolu=a.pano_yol, max_kare=a.max_kare
        )
        analiz_yazdir(rapor, renk)
        sozlesme = rapor.to_contract()

    if a.json_yol:
        with open(a.json_yol, "w", encoding="utf-8") as f:
            json.dump(sozlesme, f, ensure_ascii=False, indent=2)
        print(renk.gri(f"  JSON yazıldı: {a.json_yol}"))
    if a.isi_yol:
        print(renk.gri(f"  ısı haritası: {a.isi_yol}"))
    if a.pano_yol:
        print(renk.gri(f"  pano: {a.pano_yol}"))

    return CIKIS_KODU.get(rapor.decision, 0)


if __name__ == "__main__":
    raise SystemExit(main())
