"""
Gerçek ve sentetik veri setleri için standart benchmark adaptörü.

Desteklenen yerel düzenler:
  - `csv`          : Türkçe (`dosya,etiket,alt_tur`) veya İngilizce
                     (`path/filepath/file,label,subtype/method/manipulation`) şemalı CSV.
  - `dizin`        : `--gercek-dizin` ve `--sahte-dizin` (veya `real`/`fake`, `gercek`/`saldiri`).
  - `faceforensics`: `original_sequences/**` (gerçek) ve `manipulated_sequences/<yontem>/**` (sahte).
  - `celebdf`      : `List_of_testing_videos.txt` (resmî 1=gerçek, 0=sahte kuralı) veya
                     `Celeb-real`/`YouTube-real` vs `Celeb-synthesis`.
  - `genimage`     : `<uretici>/{train,val}/{nature,real}` (gerçek) vs `ai`/`fake` (sahte).
  - `casia_fasd`   : `real`/`bonafide` vs `attack`/`spoof` alt dizinleri veya CASIA-FASD
                     dosya adı kuralı (`1`,`2`,`HR_1` -> gerçek; `3..8`,`HR_2..HR_4` -> sahte).
  - `auto`         : yerel dizin yapısından en uygun adaptörü otomatik seçer.

Metrik dürüstlüğü kuralı: veri kaynağı (`sentetik` / `gercek`) her zaman açıkça
etiketlenir; sentetik setler asla sessizce `gercek` olarak işaretlenmez.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

from pad.io_utils import GORUNTU_UZANTILARI, VIDEO_UZANTILARI

DESTEKLENEN_FORMATLAR = (
    "auto",
    "csv",
    "dizin",
    "faceforensics",
    "celebdf",
    "genimage",
    "casia_fasd",
)
MEDYA_UZANTILARI = GORUNTU_UZANTILARI | VIDEO_UZANTILARI

_GERCEK_ETIKETLER = {
    "0",
    "gercek",
    "real",
    "bonafide",
    "bona_fide",
    "original",
    "nature",
    "live",
    "authentic",
}
_SAHTE_ETIKETLER = {
    "1",
    "sahte",
    "fake",
    "saldiri",
    "attack",
    "spoof",
    "manipulated",
    "ai",
    "synthetic",
    "deepfake",
}
_SENTETIK_IPUCLARI = ("eval_deepfake", "data/eval", "data\\eval", "sentetik", "synthetic")


@dataclass(frozen=True)
class BenchmarkOrnek:
    yol: str
    etiket: int  # 0 = gerçek/bonafide, 1 = sahte/saldırı
    alt_tur: str
    medya_turu: str  # "goruntu" | "video"
    veri_seti: str = ""


@dataclass
class VeriKumesi:
    ornekler: list[BenchmarkOrnek]
    veri_kaynagi: str  # "sentetik" | "gercek"
    veri_seti: str
    format: str
    kok: str


def _medya_turu(yol: Path) -> str:
    return "video" if yol.suffix.lower() in VIDEO_UZANTILARI else "goruntu"


def _etiket_coz(deger: str) -> int:
    t = str(deger).strip().lower()
    if t in _GERCEK_ETIKETLER:
        return 0
    if t in _SAHTE_ETIKETLER:
        return 1
    raise ValueError(f"tanınmayan etiket değeri: {deger!r}")


def _medya_dosyalari(kok: Path) -> list[Path]:
    if not kok.exists():
        return []
    return sorted(p for p in kok.rglob("*") if p.is_file() and p.suffix.lower() in MEDYA_UZANTILARI)


def _sentetik_mi_tahmin(yol_metin: str, format_adi: str) -> bool:
    if format_adi in ("faceforensics", "celebdf", "genimage", "casia_fasd"):
        return False
    low = yol_metin.lower()
    return any(ipucu in low for ipucu in _SENTETIK_IPUCLARI)


def _kaynak_belirle(istenen: str, yol_metin: str, format_adi: str, csv_kaynaklar: set[str] | None = None) -> str:
    if istenen in ("sentetik", "gercek"):
        return istenen
    if istenen != "otomatik":
        raise ValueError(f"geçersiz veri_kaynagi: {istenen!r}")
    if csv_kaynaklar:
        if "sentetik" in csv_kaynaklar:
            return "sentetik"
        if "gercek" in csv_kaynaklar:
            return "gercek"
    return "sentetik" if _sentetik_mi_tahmin(yol_metin, format_adi) else "gercek"


def csv_yukle(
    csv_yolu: str | os.PathLike[str],
    kok_dizin: str | os.PathLike[str] | None = None,
    veri_kaynagi: str = "otomatik",
    veri_seti: str = "",
) -> VeriKumesi:
    csv_p = Path(csv_yolu).resolve()
    if not csv_p.exists():
        raise FileNotFoundError(f"CSV bulunamadı: {csv_p}")
    kok = Path(kok_dizin).resolve() if kok_dizin else csv_p.parent

    ornekler: list[BenchmarkOrnek] = []
    csv_kaynaklar: set[str] = set()
    with csv_p.open("r", encoding="utf-8-sig", newline="") as f:
        okuyucu = csv.DictReader(f)
        if not okuyucu.fieldnames:
            raise ValueError(f"CSV başlığı boş: {csv_p}")
        alanlar = {ad.strip().lower(): ad for ad in okuyucu.fieldnames}
        yol_kol = next(
            (alanlar[k] for k in ("dosya", "path", "filepath", "file", "relpath") if k in alanlar),
            None,
        )
        etiket_kol = next(
            (alanlar[k] for k in ("etiket", "label", "target", "class") if k in alanlar),
            None,
        )
        alt_kol = next(
            (
                alanlar[k]
                for k in ("alt_tur", "subtype", "method", "manipulation", "attack_type", "generator")
                if k in alanlar
            ),
            None,
        )
        kaynak_kol = next(
            (alanlar[k] for k in ("veri_kaynagi", "data_source", "source_type") if k in alanlar),
            None,
        )
        if yol_kol is None or etiket_kol is None:
            raise ValueError(
                f"CSV gerekli kolonları içermiyor (dosya/path ve etiket/label). Bulunan: {okuyucu.fieldnames}"
            )
        for satir in okuyucu:
            ham_yol = str(satir.get(yol_kol, "")).strip()
            if not ham_yol:
                continue
            p = Path(ham_yol)
            if not p.is_absolute():
                p = (kok / p).resolve()
            et = _etiket_coz(satir[etiket_kol])
            alt = str(satir.get(alt_kol, "")).strip() if alt_kol else ""
            if not alt:
                alt = "gercek" if et == 0 else "sahte"
            if kaynak_kol:
                k_val = str(satir.get(kaynak_kol, "")).strip().lower()
                if k_val in ("sentetik", "synthetic"):
                    csv_kaynaklar.add("sentetik")
                elif k_val in ("gercek", "real"):
                    csv_kaynaklar.add("gercek")
            ornekler.append(
                BenchmarkOrnek(
                    yol=str(p),
                    etiket=et,
                    alt_tur=alt,
                    medya_turu=_medya_turu(p),
                    veri_seti=veri_seti or csv_p.parent.name,
                )
            )

    if not ornekler:
        raise ValueError(f"CSV içinde örnek bulunamadı: {csv_p}")
    kaynak = _kaynak_belirle(veri_kaynagi, str(csv_p), "csv", csv_kaynaklar)
    return VeriKumesi(
        ornekler=ornekler,
        veri_kaynagi=kaynak,
        veri_seti=veri_seti or csv_p.parent.name,
        format="csv",
        kok=str(kok),
    )


def iki_dizin_yukle(
    gercek_dizin: str | os.PathLike[str] | None,
    sahte_dizin: str | os.PathLike[str] | None,
    veri_kaynagi: str = "otomatik",
    veri_seti: str = "",
) -> VeriKumesi:
    ornekler: list[BenchmarkOrnek] = []
    kok_parcalari: list[str] = []
    for etiket, dizin, varsayilan_alt in ((0, gercek_dizin, "gercek"), (1, sahte_dizin, "sahte")):
        if not dizin:
            continue
        p = Path(dizin).resolve()
        kok_parcalari.append(str(p))
        for dosya in _medya_dosyalari(p):
            rel = dosya.relative_to(p)
            alt = rel.parts[0] if len(rel.parts) > 1 else varsayilan_alt
            ornekler.append(
                BenchmarkOrnek(
                    yol=str(dosya),
                    etiket=etiket,
                    alt_tur=alt,
                    medya_turu=_medya_turu(dosya),
                    veri_seti=veri_seti or p.name,
                )
            )
    if not ornekler:
        raise ValueError("belirtilen dizinlerde görüntü/video bulunamadı")
    ana_kok = kok_parcalari[0]
    kaynak = _kaynak_belirle(veri_kaynagi, " ".join(kok_parcalari), "dizin")
    return VeriKumesi(
        ornekler=ornekler,
        veri_kaynagi=kaynak,
        veri_seti=veri_seti or Path(ana_kok).parent.name,
        format="dizin",
        kok=ana_kok,
    )


def faceforensics_yukle(
    kok: str | os.PathLike[str], veri_kaynagi: str = "gercek", veri_seti: str = "FaceForensics++"
) -> VeriKumesi:
    kok_p = Path(kok).resolve()
    ornekler: list[BenchmarkOrnek] = []
    for dosya in _medya_dosyalari(kok_p / "original_sequences"):
        ornekler.append(
            BenchmarkOrnek(
                yol=str(dosya),
                etiket=0,
                alt_tur="original",
                medya_turu=_medya_turu(dosya),
                veri_seti=veri_seti,
            )
        )
    manip = kok_p / "manipulated_sequences"
    if manip.exists():
        for alt_dizin in sorted(d for d in manip.iterdir() if d.is_dir()):
            for dosya in _medya_dosyalari(alt_dizin):
                ornekler.append(
                    BenchmarkOrnek(
                        yol=str(dosya),
                        etiket=1,
                        alt_tur=alt_dizin.name,
                        medya_turu=_medya_turu(dosya),
                        veri_seti=veri_seti,
                    )
                )
    if not ornekler:
        raise ValueError(f"FaceForensics++ düzeninde örnek bulunamadı: {kok_p}")
    kaynak = _kaynak_belirle(veri_kaynagi, str(kok_p), "faceforensics")
    return VeriKumesi(ornekler=ornekler, veri_kaynagi=kaynak, veri_seti=veri_seti, format="faceforensics", kok=str(kok_p))


def celebdf_yukle(
    kok: str | os.PathLike[str], veri_kaynagi: str = "gercek", veri_seti: str = "Celeb-DF"
) -> VeriKumesi:
    """
    Celeb-DF adaptörü.

    NOT: Resmî `List_of_testing_videos.txt` biçiminde etiket kuralı terstir:
    `1` = gerçek (`Celeb-real`/`YouTube-real`), `0` = sahte (`Celeb-synthesis`).
    """
    kok_p = Path(kok).resolve()
    liste_dosyasi = kok_p / "List_of_testing_videos.txt"
    ornekler: list[BenchmarkOrnek] = []
    if liste_dosyasi.exists():
        for satir in liste_dosyasi.read_text(encoding="utf-8", errors="replace").splitlines():
            parcalar = satir.strip().split(maxsplit=1)
            if len(parcalar) != 2:
                continue
            ham_et, rel = parcalar
            dosya = (kok_p / rel).resolve()
            if not dosya.exists():
                continue
            rel_low = rel.lower()
            if "real" in rel_low and "synthesis" not in rel_low:
                et, alt = 0, Path(rel).parts[0]
            elif "synthesis" in rel_low or "fake" in rel_low:
                et, alt = 1, Path(rel).parts[0]
            elif ham_et == "1":
                et, alt = 0, "celeb_real"
            elif ham_et == "0":
                et, alt = 1, "celeb_synthesis"
            else:
                continue
            ornekler.append(
                BenchmarkOrnek(
                    yol=str(dosya),
                    etiket=et,
                    alt_tur=alt,
                    medya_turu=_medya_turu(dosya),
                    veri_seti=veri_seti,
                )
            )
    else:
        for klasor, et in (("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)):
            for dosya in _medya_dosyalari(kok_p / klasor):
                ornekler.append(
                    BenchmarkOrnek(
                        yol=str(dosya),
                        etiket=et,
                        alt_tur=klasor,
                        medya_turu=_medya_turu(dosya),
                        veri_seti=veri_seti,
                    )
                )
    if not ornekler:
        raise ValueError(f"Celeb-DF düzeninde örnek bulunamadı: {kok_p}")
    kaynak = _kaynak_belirle(veri_kaynagi, str(kok_p), "celebdf")
    return VeriKumesi(ornekler=ornekler, veri_kaynagi=kaynak, veri_seti=veri_seti, format="celebdf", kok=str(kok_p))


def genimage_yukle(
    kok: str | os.PathLike[str], veri_kaynagi: str = "gercek", veri_seti: str = "GenImage"
) -> VeriKumesi:
    kok_p = Path(kok).resolve()
    ornekler: list[BenchmarkOrnek] = []
    for dosya in _medya_dosyalari(kok_p):
        parcalar = [p.lower() for p in dosya.relative_to(kok_p).parts[:-1]]
        if not parcalar:
            continue
        if "nature" in parcalar or "real" in parcalar:
            et = 0
            alt = "nature"
        elif "ai" in parcalar or "fake" in parcalar:
            et = 1
            uretici = next(
                (
                    orig
                    for orig in dosya.relative_to(kok_p).parts[:-1]
                    if orig.lower() not in {"ai", "fake", "val", "train", "test", "imagenet_ai"}
                ),
                "ai",
            )
            alt = uretici
        else:
            continue
        ornekler.append(
            BenchmarkOrnek(
                yol=str(dosya),
                etiket=et,
                alt_tur=alt,
                medya_turu=_medya_turu(dosya),
                veri_seti=veri_seti,
            )
        )
    if not ornekler:
        raise ValueError(f"GenImage düzeninde örnek bulunamadı: {kok_p}")
    kaynak = _kaynak_belirle(veri_kaynagi, str(kok_p), "genimage")
    return VeriKumesi(ornekler=ornekler, veri_kaynagi=kaynak, veri_seti=veri_seti, format="genimage", kok=str(kok_p))


def casia_fasd_yukle(
    kok: str | os.PathLike[str], veri_kaynagi: str = "gercek", veri_seti: str = "CASIA-FASD"
) -> VeriKumesi:
    kok_p = Path(kok).resolve()
    ornekler: list[BenchmarkOrnek] = []
    for dosya in _medya_dosyalari(kok_p):
        parcalar = [p.lower() for p in dosya.relative_to(kok_p).parts[:-1]]
        ad = dosya.stem.upper()
        if any(k in parcalar for k in ("real", "bonafide", "bona_fide", "live")):
            et, alt = 0, "bonafide"
        elif any(k in parcalar for k in ("attack", "spoof", "fake")):
            et, alt = 1, "attack"
        elif ad in ("1", "2", "HR_1"):
            et, alt = 0, "bonafide"
        elif ad in ("3", "4", "HR_2"):
            et, alt = 1, "warped"
        elif ad in ("5", "6", "HR_3"):
            et, alt = 1, "cut"
        elif ad in ("7", "8", "HR_4"):
            et, alt = 1, "video"
        else:
            continue
        ornekler.append(
            BenchmarkOrnek(
                yol=str(dosya),
                etiket=et,
                alt_tur=alt,
                medya_turu=_medya_turu(dosya),
                veri_seti=veri_seti,
            )
        )
    if not ornekler:
        raise ValueError(f"CASIA-FASD düzeninde örnek bulunamadı: {kok_p}")
    kaynak = _kaynak_belirle(veri_kaynagi, str(kok_p), "casia_fasd")
    return VeriKumesi(ornekler=ornekler, veri_kaynagi=kaynak, veri_seti=veri_seti, format="casia_fasd", kok=str(kok_p))


def _format_tespit(kok_p: Path) -> str:
    if (kok_p / "etiketler.csv").exists() or (kok_p / "labels.csv").exists() or (kok_p / "manifest.csv").exists():
        return "csv"
    if (kok_p / "original_sequences").exists() or (kok_p / "manipulated_sequences").exists():
        return "faceforensics"
    if (
        (kok_p / "List_of_testing_videos.txt").exists()
        or (kok_p / "Celeb-real").exists()
        or (kok_p / "Celeb-synthesis").exists()
    ):
        return "celebdf"
    altlar = {p.name.lower() for p in kok_p.iterdir() if p.is_dir()} if kok_p.is_dir() else set()
    if {"gercek", "saldiri"} <= altlar or {"gercek", "sahte"} <= altlar or {"real", "fake"} <= altlar or {"real", "attack"} <= altlar or {"bonafide", "attack"} <= altlar:
        return "dizin"
    if any(p.is_dir() and p.name.lower() in {"nature", "ai"} for p in kok_p.rglob("*")):
        return "genimage"
    return "casia_fasd"


def veri_kumesi_yukle(
    set_yolu: str | os.PathLike[str] | None = None,
    csv_yolu: str | os.PathLike[str] | None = None,
    gercek_dizin: str | os.PathLike[str] | None = None,
    sahte_dizin: str | os.PathLike[str] | None = None,
    format: str = "auto",
    veri_kaynagi: str = "otomatik",
    veri_seti: str = "",
    max_ornek: int | None = None,
) -> VeriKumesi:
    fmt = format.lower().strip()
    if fmt not in DESTEKLENEN_FORMATLAR:
        raise ValueError(f"desteklenmeyen format: {format!r}. Seçenekler: {DESTEKLENEN_FORMATLAR}")

    if csv_yolu:
        kume = csv_yukle(csv_yolu, kok_dizin=set_yolu, veri_kaynagi=veri_kaynagi, veri_seti=veri_seti)
    elif gercek_dizin or sahte_dizin:
        kume = iki_dizin_yukle(gercek_dizin, sahte_dizin, veri_kaynagi=veri_kaynagi, veri_seti=veri_seti)
    else:
        if not set_yolu:
            raise ValueError("set_yolu, csv_yolu veya gercek_dizin/sahte_dizin verilmelidir")
        kok_p = Path(set_yolu).resolve()
        if not kok_p.exists():
            raise FileNotFoundError(f"veri seti yolu bulunamadı: {kok_p}")
        secilen = _format_tespit(kok_p) if fmt == "auto" else fmt
        if secilen == "csv":
            csv_ad = next(
                (kok_p / ad for ad in ("etiketler.csv", "labels.csv", "manifest.csv") if (kok_p / ad).exists()),
                None,
            )
            if csv_ad is None:
                raise FileNotFoundError(f"CSV etiketi bulunamadı: {kok_p}")
            kume = csv_yukle(csv_ad, kok_dizin=kok_p, veri_kaynagi=veri_kaynagi, veri_seti=veri_seti)
        elif secilen == "faceforensics":
            kume = faceforensics_yukle(
                kok_p,
                veri_kaynagi="gercek" if veri_kaynagi == "otomatik" else veri_kaynagi,
                veri_seti=veri_seti or "FaceForensics++",
            )
        elif secilen == "celebdf":
            kume = celebdf_yukle(
                kok_p,
                veri_kaynagi="gercek" if veri_kaynagi == "otomatik" else veri_kaynagi,
                veri_seti=veri_seti or "Celeb-DF",
            )
        elif secilen == "genimage":
            kume = genimage_yukle(
                kok_p,
                veri_kaynagi="gercek" if veri_kaynagi == "otomatik" else veri_kaynagi,
                veri_seti=veri_seti or "GenImage",
            )
        elif secilen == "casia_fasd":
            kume = casia_fasd_yukle(
                kok_p,
                veri_kaynagi="gercek" if veri_kaynagi == "otomatik" else veri_kaynagi,
                veri_seti=veri_seti or "CASIA-FASD",
            )
        else:
            alt_map = {p.name.lower(): p for p in kok_p.iterdir() if p.is_dir()}
            g_dir = next((alt_map[k] for k in ("gercek", "real", "bonafide") if k in alt_map), None)
            s_dir = next((alt_map[k] for k in ("sahte", "saldiri", "fake", "attack") if k in alt_map), None)
            kume = iki_dizin_yukle(g_dir, s_dir, veri_kaynagi=veri_kaynagi, veri_seti=veri_seti or kok_p.name)

    if max_ornek is not None and max_ornek > 0 and len(kume.ornekler) > max_ornek:
        # Sınıf dengesini mümkün olduğunca koruyarak alt-örnekle
        gercek = [o for o in kume.ornekler if o.etiket == 0]
        sahte = [o for o in kume.ornekler if o.etiket == 1]
        yari = max_ornek // 2
        secili = gercek[:yari] + sahte[: max_ornek - len(gercek[:yari])]
        if len(secili) < max_ornek:
            secili.extend(gercek[yari : yari + (max_ornek - len(secili))])
        kume.ornekler = secili
    return kume
