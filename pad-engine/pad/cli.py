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


def tam_yazdir(birlesik, renk: Renk) -> None:
    """Tek geçişli PAD + Deepfake birleşik raporu çıktısı."""
    print()
    print(renk.bakir(renk.kalin("  PAD Engine · Birleşik Tek Geçişli Analiz (PAD + Deepfake)")))
    print(renk.gri(f"  {birlesik.benzersiz_kanal_sayisi} benzersiz kanal tek seferde çalıştırıldı — model kullanılmadı"))
    print(renk.gri(f"  kaynak: {birlesik.pad.kaynak}"))
    print()
    print(f"  BİRLEŞİK RİSK  {_risk_cubugu(birlesik.birlesik_risk, renk)}  "
          f"{renk.kalin(f'{birlesik.birlesik_risk:.0f}/100')}")
    print(f"  BİRLEŞİK KARAR {_karar_renk(renk, birlesik.birlesik_karar, birlesik.birlesik_karar)}   "
          f"BULGU: {renk.kalin(birlesik.birincil_bulgu)}   süre: {birlesik.elapsed_ms:.0f}ms")
    print()
    print(renk.gri("  " + birlesik.aciklama))
    print()
    print(f"  • PAD Motoru       : {birlesik.pad.risk_score:5.1f}/100  {birlesik.pad.decision:<16s}  ({birlesik.pad.attack_type})")
    print(f"  • Deepfake Süzgeci : {birlesik.deepfake.risk:5.1f}/100  {birlesik.deepfake.karar:<16s}  ({birlesik.deepfake.pad.attack_type})")
    print()
    print(renk.bakir("  Süzgeç katmanları (Deepfake)"))
    for i, k in enumerate(birlesik.deepfake.katmanlar, start=1):
        if not k.olculdu:
            durum = renk.gri("ölçülemedi")
            skor = renk.gri("  — ")
        elif k.takildi:
            durum = renk.kirmizi("TAKILDI")
            skor = renk.kirmizi(f"{k.skor:.2f}")
        else:
            durum = renk.yesil("geçti")
            skor = renk.yesil(f"{k.skor:.2f}")
        print(f"    {i}. {k.baslik:<32s} {skor}  güven {k.guven:.2f}  {durum}")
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
        p.add_argument("--html", dest="html_yol", default=None, help="çevrimdışı etkileşimli HTML rapor")
        p.add_argument("--kanallar", default=None, help="virgülle ayrılmış kanal listesi")
        p.add_argument("--profil", default=None, help="sürümlü kalibrasyon profili (thresholds.json)")
        p.add_argument("--paralel", action="store_true", help="kanalları deterministik paralel çalıştır")
        p.add_argument("--max-kare", type=int, default=60)
        return p

    _ortak(alt.add_parser("analiz", help="sunum saldırısı (PAD) analizi"))
    _ortak(
        alt.add_parser(
            "deepfake",
            help="matematiksel deepfake süzgeci (FFT·DCT·kalıntı·wavelet·bütünlük)",
        )
    )
    _ortak(
        alt.add_parser(
            "tam",
            help="tek geçişli birleşik analiz (PAD + 5 katmanlı deepfake, 15 kanal)",
        )
    )

    tara_p = alt.add_parser("tara", help="klasörü toplu olarak tara (JSONL + CSV)")
    tara_p.add_argument("hedef", help="taranacak klasör veya tek dosya")
    tara_p.add_argument("--mod", default="deepfake", choices=["deepfake", "pad", "tam"])
    tara_p.add_argument("--jsonl", dest="jsonl_yol", default=None)
    tara_p.add_argument("--csv", dest="csv_yol", default=None)
    tara_p.add_argument("--profil", default=None)
    tara_p.add_argument("--paralel", type=int, default=1, help="eşzamanlı dosya sayısı")
    tara_p.add_argument("--max-kare", type=int, default=30)
    tara_p.add_argument("--max-dosya", type=int, default=None)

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

    if a.komut == "tara":
        from pad.batch import klasor_tara

        if not os.path.exists(a.hedef):
            print(renk.kirmizi(f"HATA: hedef bulunamadı: {a.hedef}"))
            return 1
        ozet = klasor_tara(
            a.hedef,
            mod=a.mod,
            profil=a.profil,
            jsonl_yolu=a.jsonl_yol,
            csv_yolu=a.csv_yol,
            max_kare=a.max_kare,
            max_dosya=a.max_dosya,
            paralel=max(1, int(a.paralel)),
        )
        print()
        print(renk.bakir(renk.kalin(f"  Toplu Tarama Özeti  ·  mod={a.mod}")))
        print(f"  toplam: {ozet.toplam}  başarılı: {ozet.basarili}  hatalı: {ozet.hatali}  süre: {ozet.sure_ms:.0f}ms")
        print(f"  karar dağılımı: {ozet.karar_dagilimi}")
        isaretli = sorted(
            (r for r in ozet.sonuclar if r.durum == "ok" and r.risk_skoru is not None),
            key=lambda x: -(x.risk_skoru or 0.0),
        )[:5]
        if isaretli:
            print(renk.gri("  en yüksek riskli dosyalar:"))
            for r in isaretli:
                print(f"    {r.risk_skoru:5.1f}/100  {r.karar:<16s}  {os.path.basename(r.dosya)}")
        if a.jsonl_yol:
            print(renk.gri(f"  JSONL yazıldı: {a.jsonl_yol}"))
        if a.csv_yol:
            print(renk.gri(f"  CSV yazıldı:   {a.csv_yol}"))
        return 0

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

    from pad.io_utils import baglam_olustur

    ctx = baglam_olustur(a.dosya, max_kare=a.max_kare)
    kanallar = a.kanallar.split(",") if a.kanallar else None
    rapor_nesnesi = None
    if a.komut == "tam":
        from pad.unified import UnifiedAnalyzer

        birlesik = UnifiedAnalyzer(profil=a.profil, paralel=a.paralel).calistir(
            ctx, isi_haritasi_yolu=a.isi_yol, pano_yolu=a.pano_yol
        )
        tam_yazdir(birlesik, renk)
        sozlesme = birlesik.to_contract()
        karar = birlesik.birlesik_karar
        rapor_nesnesi = birlesik
    elif a.komut == "deepfake":
        from pad.deepfake import DeepfakeSuzgeci

        suzgec = DeepfakeSuzgeci(kanallar=kanallar, profil=a.profil, paralel=a.paralel)
        suzgec_raporu = suzgec.calistir(
            ctx, isi_haritasi_yolu=a.isi_yol, pano_yolu=a.pano_yol
        )
        suzgec_yazdir(suzgec_raporu, renk)
        sozlesme = suzgec_raporu.to_contract()
        karar = suzgec_raporu.karar
        rapor_nesnesi = suzgec_raporu
    else:
        motor = PadEngine(kanallar=kanallar, profil=a.profil, paralel=a.paralel)
        rapor = motor.calistir(
            ctx, isi_haritasi_yolu=a.isi_yol, pano_yolu=a.pano_yol
        )
        analiz_yazdir(rapor, renk)
        sozlesme = rapor.to_contract()
        karar = rapor.decision
        rapor_nesnesi = rapor

    if a.json_yol:
        with open(a.json_yol, "w", encoding="utf-8") as f:
            json.dump(sozlesme, f, ensure_ascii=False, indent=2)
        print(renk.gri(f"  JSON yazıldı: {a.json_yol}"))
    if a.html_yol:
        from pad.report_html import html_rapor_yaz

        html_rapor_yaz(
            rapor_nesnesi,
            a.html_yol,
            bgr=ctx.primary.bgr,
            sha256=str(ctx.meta.get("sha256", "")),
            profil_adi=os.path.basename(a.profil) if a.profil else "varsayilan",
        )
        print(renk.gri(f"  HTML rapor yazıldı: {a.html_yol}"))
    if a.isi_yol:
        print(renk.gri(f"  ısı haritası: {a.isi_yol}"))
    if a.pano_yol:
        print(renk.gri(f"  pano: {a.pano_yol}"))

    return CIKIS_KODU.get(karar, 0)


if __name__ == "__main__":
    raise SystemExit(main())
