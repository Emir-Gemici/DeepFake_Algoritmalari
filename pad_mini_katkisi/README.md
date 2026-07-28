# `pad_mini` katkısı — CFA / sensör kaynak tutarlılığı

Bu klasör, takımın `pad_mini` PreControl deposuna ayrıca eklenen modülün
kopyasıdır. Buradaki `pad-engine/` motorundan **farklı bir mimariye** göre
yazıldığı için ayrı tutuldu; iki kod tabanı karıştırılmamalıdır.

## Neden ayrı bir mimari

`pad_mini`, her yöntemin şu sözleşmeyi doldurmasını şart koşar: `MethodResult`
(kanıt ailesi, destek durumu, ham ölçümler, normalize skor, güvenilirlik,
gerekçe kodları, çalışma süresi). Kararlar iki aşamada birleşir — önce aile
içinde güvenilirlikle ağırlıklı ortalama, sonra saldırı türüne göre aileler
arası. Öğrenilmiş hiçbir bileşen kabul edilmez.

## Modülün yeri

`pad_mini` deposunda FFT, DCT, moiré, wavelet ve kalıntı yöntemleri zaten
vardı; ancak hepsi *yeniden yakalama*ya bakıyor ve hepsi aynı yeniden
boyutlandırılmış gri crop'u okuyor, yani birbirleriyle ilintili. Deponun kendi
`limitations.md` belgesi deepfake enjeksiyonunun kapsanmadığını yazıyordu ve
`config.py` içinde `sensor_inconsistency_score` çıktısı **boş** bırakılmıştı.

Bu modül o boşluğu dolduruyor: yeni ve gerçekten bağımsız bir `sensor` kanıt
ailesi kuruyor, çünkü yeniden örneklenmemiş örnekleme ızgarasını okuyan başka
yöntem yok.

## Ne ölçüyor

`e = G − K*G` demosaic tahmin hatasının periyot-2 çapraz grup kontrastı.
Yeşil, Bayer hücresinde çapraz (quincunx) düzende örneklendiği için ayrım dört
faz değil iki çapraz gruptur: `A={(0,0),(1,1)}`, `B={(0,1),(1,0)}`. Bu nicelik
`e²` haritasının Nyquist-çapraz bileşenidir, yani ayrıca FFT gerekmez.

**Skorlanan tek şey yüz ile arka plan arasındaki farktır.** İzin yokluğu
skorlanmaz; arka planda okunabilir iz yoksa modül kanıt üretmek yerine
`unsupported` döner.

## Kurulum

Dosyalar `pad_mini/` köküne kopyalanır ve şu bağlantılar yapılır:

1. `config.py` — `EXPERIMENTAL_CFA_*` sabitleri, `MODEL_FREE_MODULE_ENABLED`,
   `MODEL_FREE_MODE_MODULES["RESEARCH"]`, `attack_family_weights` içinde
   `sensor_inconsistency_score: {"sensor": 1.0}` ve
   `expected_family_methods["sensor"] = 1`.
2. `model_free_pre_control_application.py` — import, controller örneği,
   `analysis_modules` kaydı, method contract girdisi (`"sensor"` ailesi),
   debug görselleri ve `shutdown` içinde `reset()`.
3. `pre_control.py` — uyumluluk katmanına export.

Modül bilinçli olarak yalnızca **RESEARCH** modunda çalışır; kalibrasyon verisi
oluşana kadar varsayılan BALANCED kararına katılmaz.

## Test

```bash
cd pad_mini
set PYTHONPATH=%CD%
py -3 tests/test_cfa_pre_control.py -v
```

Yedi test: Bayer pozitif kontrolü, tutarlı kare negatifi, eklenmiş yüz
pozitifi, yokluğun kanıt sayılmaması, yeniden örneklenmiş ROI reddi, aynalama
değişmezliği ve debug görselleri.
