"""
Analiz kanalları.

Her modül kendi kanalını `@kanal_kaydet` ile kayıt defterine ekler; buradaki
import'lar o kaydı tetikler. Yeni kanal eklemek için dosyayı yazıp aşağıya bir
import satırı eklemek yeterlidir.

İki iş yükü, iki kanal listesi
------------------------------
`VARSAYILAN_SIRA` — SUNUM SALDIRISI (PAD) tespiti: canlı doğrulamada birinin
ekrandan/kağıttan kimlik kandırması. 11 kanal.

`DEEPFAKE_SIRA` — ÜRETİLMİŞ/DÜZENLENMİŞ İÇERİK tespiti: fotoğraf ya da
videonun kendisi sentetik mi, yüzü değiştirilmiş mi. Aynı matematiksel
çekirdeği (FFT, DCT, moiré, kalıntı, wavelet) kullanır ama farklı kanallarla
genişletir ve farklı ağırlıklandırılır (bkz. `pad/deepfake.py`).

Kanallar KAYITTA ortaktır; ayrım yalnızca hangi listenin çalıştırıldığındadır.
Bu sayede bir görüntü tek geçişte her iki yükten de geçirilebilir.
"""

from . import (
    blend,  # noqa: F401
    cfa,  # noqa: F401
    compression,  # noqa: F401
    dct_jpeg,  # noqa: F401
    genai_spectrum,  # noqa: F401
    moire,  # noqa: F401
    residual,  # noqa: F401
    rppg,  # noqa: F401
    screen_edge,  # noqa: F401
    sharpness,  # noqa: F401
    specular,  # noqa: F401
    temporal,  # noqa: F401
    temporal_genai,  # noqa: F401
    texture,  # noqa: F401
    wavelet,  # noqa: F401
)

# Sunum saldırısı (PAD) motorunun varsayılan sırası (tek kare -> video).
VARSAYILAN_SIRA = [
    "moire",
    "doku",
    "wavelet",
    "residual",
    "keskinlik",
    "parlama",
    "ekran_kenari",
    "dct_jpeg",
    "sikistirma",
    "rppg",
    "zamansal",
]

# Deepfake matematiksel süzgecinin sırası. Süzgeç katmanları `pad/deepfake.py`
# içinde tanımlıdır; buradaki sıra yalnızca çalıştırma sırasıdır (ucuzdan
# pahalıya: tek kare spektral ölçümler önce, video zaman serileri sonra).
DEEPFAKE_SIRA = [
    "genai_spektrum",
    "moire",
    "dct_jpeg",
    "residual",
    "sensor_izi",
    "wavelet",
    "harman_siniri",
    "zamansal_genai",
]
