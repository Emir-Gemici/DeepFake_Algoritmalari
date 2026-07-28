# DeepFake Algoritmaları — modelsiz matematiksel tespit

Deepfake fotoğraf ve videoların **eğitilmiş hiçbir model kullanmadan**, art arda
gelen matematiksel süzgeçlerden geçirilerek incelenmesi. Her karar bir ölçüme ve
o ölçümün eşiğine kadar geri izlenebilir; hiçbir aşamada CNN, ViT, SVM ya da
öğrenilmiş bir füzyon katmanı yoktur.

Amaç, model hazırlanana kadar çalışan **ve** model hazırlandıktan sonra onun
kararını denetleyebilen, açıklanabilir bir temel sağlamaktır.

---

## Depo yapısı

| Klasör | Ne var |
|---|---|
| `pad-engine/` | Bağımsız, çalışır durumdaki matematiksel süzgeç motoru: 15 analiz kanalı, iki iş yükü (sunum saldırısı + deepfake), CLI, REST servisi, tarayıcı demosu, kalibrasyon ve değerlendirme araçları. |
| `pad_mini_katkisi/` | Takımın `pad_mini` deposuna ayrıca eklenen CFA/sensör kaynak-tutarlılığı modülü ve testleri. Farklı bir mimariye (PreControl sözleşmesi) göre yazıldığı için ayrı tutuldu. |

---

## Matematiksel süzgeç: beş katman

Bir görüntü ya da video, her biri **bağımsız bir fiziksel/istatistiksel iz**
arayan beş katmandan geçer. İçerik katmanlardan birine takılırsa kanıt birikir,
hiçbirine takılmazsa temiz sayılır.

```
görüntü / video
      │
 1. FFT       genai_spektrum · moire
              2x büyütme kafesi, güç yasası kırılması, ekran piksel ızgarası
 2. DCT       dct_jpeg
              8x8 kuantalama kafesi, bölgesel sıkıştırma tutarsızlığı
 3. KALINTI   residual · sensor_izi
              R = I − G_σ*I momentleri, gradyan yön entropisi, CFA sensör izi
 4. WAVELET   wavelet
              Haar LL/LH/HL/HH, ölçekler arası bozunum, yön asimetrisi
 5. BÜTÜNLÜK  harman_siniri · zamansal_genai
              yüz ovalinde dikiş izi, kare kare üretimin zamansal kararsızlığı
      │
      ▼
 0–100 risk · karar · katman dökümü · kanıt cümleleri · ısı haritası
```

**Neden tek bir ölçüm değil de katmanlar?** Çünkü hiçbir tek ölçüm bütün üretim
ailelerini görmüyor — bunu ölçtük:

- dyadik kafes yalnızca spektral kopya bırakan büyütmeleri (nearest, transposed
  conv) yakalar; bilinear büyütme iyi bir alçak geçirendir ve kopya bırakmaz;
- güç yasası kırılması bant sınırlı üretimi yakalar ama kafesi göremez;
- harmanlama sınırı yalnızca yüz yamasını görür, tam kare sentezini göremez;
- CFA yalnızca izi güçlü korunmuş görüntülerde konuşabilir.

Katmanları üst üste koymak, tek tek kör noktaların birbirini kapatmasını sağlar.

---

## Deepfake'e özgü kanallar

Bu dört kanal doğrudan **üretim/enjeksiyon** izini ölçer; diğerleri (moire,
dct_jpeg, residual, wavelet) yeniden yakalama için yazılmış olup süzgeçte
yeniden kullanılır.

### `genai_spektrum` — üretici ağ büyütme kafesi
Üretici ağların son katmanları görüntüyü 2 kat büyüterek kurar. Örnekleme
kuramına göre bu, spektral kopyaları normalize frekans düzleminde tam olarak
`{0, ±1/4, ±1/2}` kafesine bırakır. Kritik ayrım şudur: JPEG'in 8×8 blok
ızgarası da `k/8` kafesinde tepe yapar ve `2/8 = 1/4`, `4/8 = 1/2` olduğu için
yalnızca dyadik noktalara bakan bir ölçüm sıradan bir JPEG'i üretici model
sanardı. Bu yüzden `k/8` kafesi ikiye ayrılır ve **fark** ölçülür:

```
dyadik_fazlasi = z(çift kafes {0,±1/4,±1/2}) − z(tek kafes {±1/8,±3/8})
```

JPEG iki kümeyi birlikte yükseltir, fark ~0 kalır. 2x büyütme yalnızca çift
kümeyi yükseltir, fark açılır. Ölçüm böylece sıkıştırmadan arındırılmış olur.

### `sensor_izi` — CFA / demosaic sensör izi
Tek sensörlü her kamera rengi bir Bayer süzgeci arkasından örnekler; eksik yeşil
değerler demosaic ile komşulardan üretilir. Bu yüzden `e = G − K*G` tahmin
hatası periyot-2 bir enerji deseni taşır. **İzin yokluğu skorlanmaz** — yeniden
boyutlandırma, ekran görüntüsü ve ağır JPEG bu izi sıradan fotoğraflardan da
siler. Skorlanan tek şey yüz ile arka plan arasındaki farktır: aynı kadrajın iki
bölgesi aynı sensör ve kodlayıcıdan geçtiği için fark ancak yüzün başka bir
yerden gelmesinden doğabilir.

### `harman_siniri` — yüz değiştirme dikiş izi
Deepfake'lerin çoğu görüntünün tamamını üretmez; üretilen yüzü yumuşak bir
maskeyle kadraja harmanlar. İlk akla gelen ölçüm — "yüz ovalinde kalıntı
*enerjisi* basamak yapıyor mu" — işe yaramıyor ve bunu varsaymak yerine ölçtük:
gerçek görüntülerde de basamak çıkıyor, çünkü ten ile arka plan zaten farklı
içerik. Bunun yerine kalıntının **spektral karakteri** kullanılır:

```
K = log10 E_ince − log10 E_kaba
```

Bir içerik kenarı iki ölçeği birlikte değiştirir, dolayısıyla `K`'yi
değiştirmez; farklı bir üretim zincirinden gelen bir yama değiştirir.

### `zamansal_genai` — kare kare üretimin izi (video)
Video deepfake'leri kare kare üretilir. Gerçek videoda yüz bölgesinin gürültü
**istatistiği duraylıdır**: gürültünün kendisi değişir, dağılımı değişmez. Tüm
göstergeler yüz/arka plan **oranı** üzerinden ölçülür, böylece kodek, pozlama ve
aydınlatma pay ve paydada sadeleşir. En ayırt edici gösterge kalıntı
basıklığının zaman içindeki kararsızlığı çıktı (ölçüm: gerçek 0.13–0.59, sahte
4.5–8.2).

---

## Kurulum ve kullanım

```bash
pip install numpy opencv-python scipy scikit-learn matplotlib fastapi uvicorn
```

```bash
cd pad-engine

# deepfake matematiksel süzgeci
py -3 -m pad.cli deepfake supheli.jpg
py -3 -m pad.cli deepfake video.mp4 --pano rapor.png --json cikti.json

# sunum saldırısı (PAD) analizi — ekran replay, baskı, maske
py -3 -m pad.cli analiz foto.jpg

# kayıtlı kanallar ve ağırlıkları
py -3 -m pad.cli kanallar
```

Çıkış kodu otomasyon için: `KABUL→0`, `INSAN_INCELEMESI→2`, `RED→3`.

### Eşikleri yeniden kalibre etme

Eşikler tahminle değil **ölçümle** konur. Araç, kanalların saf ölçüm
fonksiyonlarını bilinen pozitif/negatif örneklere uygulayıp her göstergenin
erişilebilir aralığını basar:

```bash
py -3 tools/kalibre_deepfake.py                                   # sentetik
py -3 tools/kalibre_deepfake.py --dizin GERCEKLER --sahte-dizin SAHTELER
```

Gerçek bir deepfake veri kümesi (FaceForensics++, Celeb-DF, DFDC gibi izinli
setler) elinize geçtiğinde doğru kullanım ikincisidir.

### Değerlendirme

```bash
py -3 tools/make_deepfake_dataset.py --adet 32 --cikti data/eval_deepfake
py -3 tools/evaluate_deepfake.py --set data/eval_deepfake --cikti data/rapor_deepfake
```

---

## Dürüstlük notu — bu sayılar ne değildir

Depodaki bütün metrikler **sentetik** değerlendirme setlerinden gelir. Bu
örnekler gerçek bir üretici ağın çıktısı değil, üretici ağların bıraktığı
fiziksel izlerin (2x büyütme kafesi, bant sınırı, CFA yokluğu, harmanlama
basamağı, kare kare yeniden üretim) modellenmiş vekilleridir.

Buradaki sayılar algoritmaların **ayırt etme yeteneğini** gösterir; sahada elde
edilecek doğruluğu göstermez. Gerçek veriyle yeniden kalibrasyon şarttır.

Bilinen sınırlar:

- Eşikler deneyseldir ve cihaza göre kalibre edilmelidir.
- Tamamen sentetik bir karede (yüz ve arka plan eşit derecede izsiz) CFA kanalı
  tespit değil "ölçülemedi" üretir — bu bilinçli bir tercihtir.
- `harman_siniri` yalnızca yüz bulunduğunda çalışır; sığ alan derinliği
  (portre modu) ölçtüğü şeyi taklit edebilir, tespit edildiğinde güven düşürülür.
- Yüksek çözünürlüklü ekran ya da kaliteli baskı hedeflenen artefaktları
  bastırabilir.
- Ölçülen bir göstergenin ayırt etmediği görüldüğünde skordan **çıkarılmıştır**
  (ör. güç yasası uyum artığı, yüz/arka plan ham enerji farkı); ayırt etmeyen
  bir ölçüyü skora sokmak kanıt uydurmaktır.

PAD ve deepfake tespiti tek başına yeterli bir güvenlik katmanı değildir;
güvenilir yakalama, enjeksiyon savunması ve kimlik doğrulamayla birlikte
kullanılmalıdır.

---

## Literatür dayanağı

- Odena, Dumoulin, Olah — *Deconvolution and Checkerboard Artifacts*, Distill 2016
- Durall, Keuper, Keuper — *Watch your Up-Convolution*, CVPR 2020
- Zhang, Karaman, Chang — *Detecting and Simulating Artifacts in GAN Fake Images*, WIFS 2019
- Corvi vd. — *On the detection of synthetic images generated by diffusion models*, ICASSP 2023
- Popescu & Farid — *Exposing Digital Forgeries in Color Filter Array Interpolated Images*, IEEE TSP 2005
- Ferrara, Bianchi, De Rosa, Piva — *Image Forgery Localization via Fine-Grained Analysis of CFA Artifacts*, IEEE TIFS 2012
- Patel, Han, Jain — *Secure Face Unlock: Spoof Detection on Smartphones*, IEEE TIFS 2016
- Garcia & Queiroz — *Face-Spoofing 2D-Detection Based on Moiré-Pattern Analysis*, IEEE TIFS 2015
- Mallat — *A Wavelet Tour of Signal Processing*
