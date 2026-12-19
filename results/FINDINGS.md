# Bulgular: ayarlar değişince val ve test puanı nasıl değişiyor?

Bu dosya `scripts/make_findings.py` ile `results/experiments.csv` tablosundan üretiliyor.
Puanlar 4 setin ortalaması, 1.0 en iyi.

## Ana çıkarımlar

- **10 setlik tam deney (en güvenilir sonuç, aşağıda):** Ajan döngüsü bütçe 10'da 10 setin hepsinde referansın
  en iyisine ulaşıyor ve rastgele aramayı açıkça geçiyor (test normalize 0.95–0.98'e 0.86). Bütçe 3–5'te ise ajan,
  rastgele arama ve "tek hak" zero-shot (hep xgboost) birbirine yakın; 4 setteki büyük düşük bütçe farkı
  genellenmedi. Geri bildirim yine fark yaratmadı; bütçe 20'de geri bildirimli ajan tekrara düşüp haklarını
  kullanamadı.

Aşağıdaki ilk maddeler 4 setlik geliştirme deneylerinden:

- **Döngü özellikle düşük bütçede değerli.** 3 hakla ajan döngüsü testte rastgele aramayı açıkça geçiyor
  (normalize 0.93'e 0.70). Zero-shot'ı da geçiyor: aynı prompt'la tek cevap 0.12, "tek hakkın var" prompt'uyla
  0.66.
- **Bütçe arttıkça yöntemler birbirine yaklaşıyor,** çünkü bu setlerde iyi bir sonuç bulmak kolaylaşıyor. Ama
  rastgele arama 20 hakta bile kapanmayan bir farkla geride: test puanı ajan 0.78-0.80, rastgele 0.64 (normalize
  0.88-0.96'ya 0.75).
- **Doyan şey geri bildirim.** Bütçe 7 modelin varsayılanlarını denemeye yetince (8 ve üstü), sonuçları gören ve
  görmeden plan yapan ajan aynı yere varıyor. Sebebi, varsayılanlardan sonra ayar yapmanın kazandırdığı payın en
  fazla 0.014 olması (grafik 7).
- **Model boyutu önemli:** 0.5B model ajan olarak çalışamıyor (1-3 eğitimden sonra bozuk cevaplar), 4B çalışıyor.
- **"Önce varsayılan" kuralı en etkili tek ayar;** zor ortam pilotunda kural kapalıyken geri bildirim bunu telafi
  edemedi.


## Puanlar (val / test)

| Ayar | Prompt | 0.5B | qwen3:4b-instruct |
|---|---|---|---|
| Temel (kural yok) | 28e66511f0 | 0.59 / 0.40 | 0.47 / 0.67 |
| + önce varsayılan | 4647ed88d8 | 0.66 / 0.46 | 1.00 / 0.66 |
| + gerekçe + overfit ipucu | c1e930028f | 0.66 / 0.46 | 1.00 / 0.80 |
| + gerekçe, ipucu yok | ee6ac58416 | 0.66 / 0.46 | 1.00 / 0.78 |

## Koşu başına davranış (eğitim sayısı / bozuk cevap)

| Ayar | 0.5B | qwen3:4b-instruct |
|---|---|---|
| Temel (kural yok) | 1.50 / 7.75 | 10.50 / 0.50 |
| + önce varsayılan | 1.50 / 6.75 | 19.75 / 0.00 |
| + gerekçe + overfit ipucu | 3.25 / 16.00 | 17.25 / 0.00 |
| + gerekçe, ipucu yok | 1.25 / 6.75 | 16.25 / 0.00 |

## Veri seti bazında test puanı

| Deney | airfoil_self_noise | california_housing | concrete_strength | kin8nm | magic_telescope | phoneme | sonar | steel_plates_fault | wall_robot_navigation | yacht_hydrodynamics |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5b-baseline | – | – | 0.50 | 0.13 | – | 0.75 | 0.21 | – | – | – |
| qwen3-baseline | – | – | 1.00 | 0.19 | – | 0.50 | 1.00 | – | – | – |
| 0.5b-defaults-first | – | – | 0.50 | 0.14 | – | 1.00 | 0.21 | – | – | – |
| qwen3-defaults-first | – | – | 1.00 | 1.00 | – | 0.50 | 0.13 | – | – | – |
| 0.5b-reason-hints | – | – | 0.50 | 0.14 | – | 1.00 | 0.21 | – | – | – |
| qwen3-reason-hints | – | – | 1.00 | 1.00 | – | 1.00 | 0.21 | – | – | – |
| 0.5b-no-hints | – | – | 0.50 | 0.14 | – | 1.00 | 0.21 | – | – | – |
| qwen3-no-hints | – | – | 1.00 | 1.00 | – | 1.00 | 0.13 | – | – | – |

## Döngü işe yarıyor mu? Geri bildirimli ajan, geri bildirimsiz ajan, rastgele arama

qwen3:4b-instruct, bütçe 20, aynı 4 set. Normalize skor: 1 = referansın en iyisi, 0 = referansın en kötüsü; 1'in üstü referansı geçmek demek.

| Yöntem | Val puanı | Test puanı | Val normalize | Test normalize | Koşu |
|---|---|---|---|---|---|
| Ajan, geri bildirimli (gerekçe + ipucu) | 1.00 | 0.80 | 1.03 | 0.98 | 4 |
| Ajan, geri bildirimli (ipucu yok) | 1.00 | 0.78 | 1.04 | 0.88 | 4 |
| Ajan, geri bildirimsiz (skorları hiç görmüyor) | 1.00 | 0.80 | 1.01 | 0.96 | 4 |
| Rastgele arama (5 seed ortalaması) | 0.85 | 0.64 | 0.98 | 0.75 | 20 |

### Yorum

- **Geri bildirimsiz ajan, geri bildirimli ajan kadar iyi çıktı.** Sebebi "önce varsayılan" kuralı: ajan ilk
  7 denemede her modeli varsayılan ayarla deniyor ve referans zaten bu 7 varsayılan denemeden oluşuyor. Yani
  geri bildirim olmasa da referansın en iyisi her zaman denenmiş oluyor ve sondaki "val'e göre en iyiyi seç"
  adımı onu buluyor. Bu kurulumda ve bu 4 sette geri bildirimin katkısı ölçülemiyor.
- **Rastgele arama daha kötü,** özellikle testte. Bazı seed'lerde iyi modeli hiç denemiyor (örneğin Kin8nm'de
  SVM'i) ya da çok kötü ayarlarla deniyor.
- **Bunun anlamı:** Şu anki puanlama ("referansın en iyisine ulaştı mı") önce-varsayılan kuralıyla kolayca
  doyuyor. Geri bildirimin değerini ölçmek için daha zor bir hedef lazım. Seçenekler: daha küçük bütçe
  (örneğin 5-8; o zaman 7 modelin hepsi denenemez), varsayılanların ötesine geçme miktarı (normalize skor),
  ya da referansı varsayılanlar yerine ayarlanmış en iyi skorlarla kurmak.


## Bütçe × yöntem

qwen3:4b-instruct, 4 set. "Model" = denenen farklı model sayısı (7 üzerinden). "En iyiyi denedi" = referansın en iyi modelini en az bir kez denediği koşuların oranı. "Doğru seçti" = seçtiği modelin doğru model listesinde olduğu koşuların oranı.

| Bütçe | Yöntem | Val puanı | Test puanı | Val normalize | Test normalize | Model | En iyiyi denedi | Doğru seçti | Koşu |
|---|---|---|---|---|---|---|---|---|---|
| 5 | Ajan, geri bildirimli | 0.79 | 0.60 | 0.93 | 0.89 | 5.0 | 50% | 75% | 4 |
| 5 | Ajan, geri bildirimsiz | 0.79 | 0.55 | 0.92 | 0.68 | 5.0 | 0% | 75% | 4 |
| 5 | Rastgele arama (5 seed) | 0.58 | 0.42 | 0.86 | 0.70 | 3.3 | 45% | 45% | 20 |
| 8 | Ajan, geri bildirimli | 1.00 | 0.80 | 1.01 | 0.97 | 7.0 | 100% | 100% | 4 |
| 8 | Ajan, geri bildirimsiz | 1.00 | 0.80 | 1.00 | 0.96 | 7.0 | 100% | 100% | 4 |
| 8 | Rastgele arama (5 seed) | 0.65 | 0.44 | 0.89 | 0.69 | 5.0 | 70% | 55% | 20 |
| 10 | Ajan, geri bildirimli | 1.00 | 0.78 | 1.04 | 0.88 | 7.0 | 100% | 100% | 12 |
| 10 | Ajan, geri bildirimsiz | 1.00 | 0.68 | 1.01 | 0.95 | 7.0 | 100% | 75% | 12 |
| 10 | Rastgele arama (5 seed) | 0.65 | 0.47 | 0.90 | 0.68 | 5.9 | 75% | 50% | 20 |
| 20 | Ajan, geri bildirimli | 1.00 | 0.78 | 1.04 | 0.88 | 7.0 | 100% | 100% | 4 |
| 20 | Ajan, geri bildirimsiz | 1.00 | 0.80 | 1.01 | 0.96 | 7.0 | 100% | 100% | 4 |
| 20 | Rastgele arama (5 seed) | 0.85 | 0.64 | 0.98 | 0.75 | 6.8 | 90% | 70% | 20 |

### Yorum

- **Düşük bütçede de geri bildirim belirgin bir fark yaratmadı.** İki ajan da bütçenin tamamını önce farklı
  modelleri varsayılan ayarla denemeye harcıyor. Bütçe 5'te 5 farklı model deneyip ayar yapmaya hiç sıra
  gelmiyor. Bütçe 8'de 7 modelin hepsini deneyip bir ayar daha yapabiliyorlar. Hangi modellerin deneneceğine
  ise ikisi de veri özetine bakıp önceden karar veriyor, sonuçlar bu kararı değiştirmiyor.
- **Bütçe 5'te ikisi de Kin8nm'de SVM'i hiç denemedi** ve düşük puan aldı (0.18). Geri bildirimli ajan test
  normalize skorunda biraz önde (0.89'a 0.68). Ama bu 4 koşuluk, tek seed'li bir fark. Ana sebebi de Sonar'da
  seçilen modelin farklı olması, Sonar'ın test seti ise çok gürültülü.
- **Rastgele arama her bütçede iki ajandan da kötü.** Ajanın değeri şu an "hangi modelleri, hangi sırayla
  deneyeceğini bilmesinden" geliyor, yani veri özetinden yaptığı ön seçimden. Sonuçlara bakarak karar
  vermesinden değil.
- **Geri bildirimin değerini ölçmek için** ajanın keşif ile ayar yapma arasında gerçekten seçim yapmak zorunda
  kaldığı bir kurulum gerekiyor. Örneğin bütçe 10-12: 7 varsayılan denemeden sonra kalan haklarla ayar
  yapılır, geri bildirim burada işe yarar. Ölçümü güvenilir yapmak için de daha çok seed ve 10 setin hepsi gerekiyor.


## Bütçe 10: geri bildirim az da olsa fark ediyor mu?

qwen3:4b-instruct, bütçe 10, "önce varsayılan" açık, sıcaklık 0.7, 3 LLM seed'i (0, 1, 2); iki ajan da aynı ayarlarla. Puan tavanı olmasın diye ham skorlar ve normalize skor kullanıldı. Fark = geri bildirimli − geri bildirimsiz, aynı set ve aynı seed eşleştirildi.

| Set | Val (gb / gbsiz) | Test (gb / gbsiz) | Val farkı ort. ± sapma | Test farkı ort. ± sapma | Eşleşme |
|---|---|---|---|---|---|
| concrete_strength | 0.9158 / 0.9177 | 0.9425 / 0.9409 | -0.0019 ± 0.0014 | +0.0015 ± 0.0023 | 3 |
| kin8nm | 0.8449 / 0.8449 | 0.8642 / 0.8642 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | 3 |
| phoneme | 0.8735 / 0.8738 | 0.8982 / 0.8892 | -0.0003 ± 0.0000 | +0.0090 ± 0.0000 | 3 |
| sonar | 0.8613 / 0.8472 | 0.7846 / 0.8325 | +0.0141 ± 0.0000 | -0.0479 ± 0.0000 | 3 |

Tüm eşleşmeler (12): val normalize farkı +0.032 (gb önde: 4, eşit: 3, gbsiz önde: 5); test normalize farkı -0.072 (gb önde: 4, eşit: 3, gbsiz önde: 5).

7 varsayılan denemeden sonra kalan haklar:

| Yöntem | Ayar denemesi (koşu başına, 3 üzerinden) | En iyi val'i iyileştirdiği koşular |
|---|---|---|
| Geri bildirimli | 2.8 | 6 / 12 |
| Geri bildirimsiz | 3.0 | 6 / 12 |

### Yorum

- **Geri bildirimin ölçülebilir bir etkisi yok.** 12 eşleşmenin 4'ünde geri bildirimli ajan, 5'inde
  geri bildirimsiz ajan önde, 3'ü eşit. Farklar küçük ve yönleri setten sete değişiyor.
- **Sette görülen tek kayda değer fark Sonar'da** (val +0.014 geri bildirimli lehine, test −0.048 aleyhine).
  Sonar'ın test seti 42 satır, tek bir örnek ~0.024 ediyor. Bu fark gürültü düzeyinde.
- **İki ajan da 7 varsayılandan sonra kalan 3 hakkı ayara harcadı** ve ikisi de 12 koşunun 6'sında en iyi
  val'i iyileştirdi. Geri bildirimsiz ajanın da iyileştirebilmesinin sebebi, sondaki "val'e göre en iyiyi
  seç" adımı: kör de ayar yapsa, iyi olan otomatik seçiliyor.
- **Seed'ler arasında sapma çok küçük** (sıcaklık 0.7'de bile koşular neredeyse aynı). Bu yüzden ortalama ±
  sapma, gürültüden çok modelin kararlılığını gösteriyor; daha çok seed büyük ihtimalle sonucu değiştirmez.
- **Sonuç:** Bu kurulumda (qwen3:4b, bu katalog, bu 4 set) sonuçları görmek ajanın kararlarını anlamlı şekilde
  iyileştirmiyor. Ajanın değeri, veri özetine bakarak hangi modelleri deneyeceğini bilmesinden geliyor.


## Zor ortam pilotu: geniş ayar aralığı, "önce varsayılan" kapalı

qwen3:4b-instruct, bütçe 10, ayar seçeneklerine uç/kötü değerler eklendi (`--search-space wide`), ajan ilk denemeden itibaren ayarları kendi seçiyor. Ajanlar: sıcaklık 0.7, 2 LLM seed'i; rastgele arama: aynı geniş katalog, 5 seed. Ham skorlar (tavansız).

| Set | Yöntem | Val | Test | Ortalama deneme val'i | Denenen model | Koşu |
|---|---|---|---|---|---|---|
| concrete_strength | Ajan, geri bildirimli | 0.9100 | 0.9339 | 0.7939 | 7.0 | 2 |
| concrete_strength | Ajan, geri bildirimsiz | 0.9155 | 0.9420 | 0.7290 | 7.0 | 2 |
| concrete_strength | Rastgele arama | 0.8986 | 0.9175 | 0.5672 | 5.4 | 5 |
| kin8nm | Ajan, geri bildirimli | 0.7057 | 0.7520 | 0.5875 | 7.0 | 2 |
| kin8nm | Ajan, geri bildirimsiz | 0.7039 | 0.7475 | 0.5508 | 7.0 | 2 |
| kin8nm | Rastgele arama | 0.7068 | 0.7304 | 0.3991 | 5.4 | 5 |
| phoneme | Ajan, geri bildirimli | 0.8752 | 0.8929 | 0.8214 | 7.0 | 2 |
| phoneme | Ajan, geri bildirimsiz | 0.8736 | 0.8853 | 0.8132 | 7.0 | 2 |
| phoneme | Rastgele arama | 0.8657 | 0.8816 | 0.6864 | 5.0 | 5 |
| sonar | Ajan, geri bildirimli | 0.8326 | 0.7614 | 0.7962 | 7.0 | 2 |
| sonar | Ajan, geri bildirimsiz | 0.8474 | 0.7730 | 0.7951 | 7.0 | 2 |
| sonar | Rastgele arama | 0.8408 | 0.7497 | 0.6351 | 5.0 | 5 |

Eşli fark, geri bildirimli − geri bildirimsiz (8 eşleşme): val -0.0042 (gb önde 4, eşit 0, gbsiz önde 4); test -0.0019 (gb önde 4, eşit 1, gbsiz önde 3); ortalama deneme val'i +0.0277.

Normalize skor ortalaması (1 = referansın en iyi varsayılanı): Ajan, geri bildirimli val 0.884 / test 0.766; Ajan, geri bildirimsiz val 0.921 / test 0.783; Rastgele arama val 0.884 / test 0.709.

### Yorum

- **Zor ortamda da geri bildirim üstünlük sağlamadı.** 8 eşleşmenin 4'ünde geri bildirimli, 4'ünde geri bildirimsiz
  ajan val'de önde; ortalama fark sıfıra yakın (val −0.004, test −0.002).
- **Geri bildirimli ajanın tek tek seçimleri biraz daha iyi** (denemelerin ortalama val'i +0.028), yani sonuçlara
  bakıp kötü ayarlardan uzaklaşıyor. Ama en iyi sonuç, ki seçilen bu, ikisinde de aynı düzeyde kalıyor.
- **Geri bildirim yanlış ders de çıkarttırabiliyor.** Kin8nm'de geri bildirimli ajan SVM'i kötü bir ayarla
  (gamma 0.001) denedi, 0.43 aldı ve SVM'e bir daha dönmedi. Oysa SVM varsayılan ayarla 0.845 veriyor ve en iyi
  model. Her iki ajan da 0.70'te kaldı. Tek bir kötü denemeyi "bu model kötü" diye okuyor.
- **Geri bildirimli ajan bazen tekrara düşüyor:** 8 koşunun 4'ünde aynı ayarları tekrar istedi ve 1-2 hakkı
  boşa gitti (stuck_repeating / max_steps). Geri bildirimsiz ajan her zaman 10 hakkın hepsini kullandı.
- **"Önce varsayılan" kuralı geri bildirimden daha değerli.** Kural açıkken iki ajan da referansa ulaşıyordu
  (normalize ≈ 1.0); kural kapalı ve geniş aralıkta ikisi de 0.88-0.92'de kaldı. Rastgele arama val'de geri
  bildirimli ajanla aynı (0.884), testte geride (0.709).
- **Sonuç:** 4B model sonuçları okuyor ve tepki veriyor, ama bu tepkiler en iyi sonucu iyileştirmiyor. Bu
  modelin değeri, sonuçlardan öğrenmesinden çok, iyi başlangıç ayarlarını ve hangi modelleri deneyeceğini
  bilmesinden geliyor. Pilot küçük (4 set, 2 seed); uzun çalıştırma bu sonucu daha sağlam hale getirir.


## Zero-shot, ajan döngüsü ve rastgele arama (bütçe 1, 3, 5)

Aynı varsayılan system prompt. Bütçe 1 = zero-shot: ajan tek bir cevap veriyor ("önce varsayılan" kuralı açık olduğundan bu fiilen bir model seçimi), o model eğitilip test ediliyor. Bütçe 3 ve 5 = döngü: sonuçları görüp bir sonraki denemeyi seçiyor. Ajan: sıcaklık 0.7, 3 LLM seed'i; rastgele arama: 5 seed. 4 set.

| Bütçe | Yöntem | Val puanı | Test puanı | Val normalize | Test normalize | En iyi modeli denedi | Doğru seçti | Koşu |
|---|---|---|---|---|---|---|---|---|
| 1 | Ajan (aynı prompt) = zero-shot | 0.01 | 0.03 | 0.04 | 0.12 | 0% | 0% | 12 |
| 1 | Ajan, "tek hakkın var" prompt'u (adil zero-shot) | 0.66 | 0.42 | 0.87 | 0.66 | 0% | 50% | 12 |
| 1 | Rastgele arama | 0.46 | 0.35 | 0.67 | 0.53 | 15% | 35% | 20 |
| 3 | Ajan (aynı prompt) | 0.59 | 0.80 | 0.87 | 0.93 | 0% | 50% | 12 |
| 3 | Rastgele arama | 0.60 | 0.43 | 0.86 | 0.70 | 30% | 50% | 20 |
| 5 | Ajan (aynı prompt) | 0.79 | 0.60 | 0.93 | 0.89 | 50% | 75% | 12 |
| 5 | Rastgele arama | 0.58 | 0.42 | 0.86 | 0.70 | 45% | 45% | 20 |

Ajanın test normalize skoru, set bazında:

| Set | Bütçe 1 | Bütçe 3 | Bütçe 5 |
|---|---|---|---|
| concrete_strength | 0.00 | 1.00 | 1.00 |
| kin8nm | 0.00 | 0.73 | 0.73 |
| phoneme | 0.00 | 0.98 | 1.00 |
| sonar | 0.47 | 1.00 | 0.84 |

Zero-shot cevapları (bütçe 1'de seçilen model): concrete_strength: ridge; kin8nm: ridge; phoneme: logistic_regression; sonar: logistic_regression.

### Yorum

- **Aynı prompt ile zero-shot çok kötü (test normalize 0.12).** Ajan tek cevabında her zaman en basit modeli seçti
  (regresyonda ridge, sınıflandırmada logistic_regression); 12 koşunun hepsinde aynı. Bunun sebebi prompt:
  "önce birkaç farklı model dene" diyor, ajan ilk adımı bir başlangıç noktası olarak görüyor, "en iyi tahmin"
  olarak değil. Yani bu, aynı prompt altında döngüsüz kullanımın sonucu; "tek hakkın var, en iyi modeli seç"
  diye ayrı bir prompt verilse zero-shot daha iyi çıkabilir.
- **Adil zero-shot ("tek hakkın var, en iyi modeli seç" diyen ayrı prompt, `--one-shot`):** ajan 12 koşunun hepsinde
  xgboost seçti. Test normalize 0.66 (val 0.87): aynı prompt'lu zero-shot'tan (0.12) ve tek hakla rastgele
  aramadan (0.53) çok iyi, ama 3 haklı döngünün (0.93) gerisinde. xgboost "genelde en iyi" bir tahmin;
  Kin8nm'de (SVM en iyisi) ve Sonar'da tutmuyor. Döngü, bu genel tahmini veriye göre düzeltiyor.
- **Döngü 3 hakla bile büyük fark yaratıyor:** test normalize 0.12 → 0.93. Sonuçları görüp daha güçlü
  modellere geçiyor (xgboost, random_forest, extra_trees).
- **Ajan döngüsü rastgele aramadan testte belirgin şekilde iyi** (bütçe 3 ve 5'te 0.89-0.93'e karşı 0.70).
  Bütçe 1'de rastgele arama ajandan iyi, çünkü ajan hep en zayıf modeli seçiyor.
- **Bütçe 3 ile 5 arasındaki test puanı farkı** (0.80 → 0.60) çoğunlukla Sonar'ın küçük test setinden; normalize
  skorlar (0.93 ve 0.89) birbirine yakın. Kin8nm'de iki bütçede de en iyi model (SVM) denenmedi.


## Tam deney: 10 veri seti

Varsayılan ayarlar (önce varsayılan açık, gerekçe alanı, ipucu yok), qwen3:4b-instruct, sıcaklık 0.7. Ajanlar 3 LLM seed'i, rastgele arama 5 seed. Bütçe 1'de geri bildirimli ajan = aynı prompt'la zero-shot. Normalize skor: 1 = referansın en iyi varsayılan modeli. ± = seed'ler arası sapma (önce her seed için setlerin ortalaması alınıyor).

| Bütçe | Yöntem | Val puanı | Test puanı | Val normalize | Test normalize | Test normalize medyan | En iyiyi denedi | Doğru seçti | Koşu |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Ajan, tek hak prompt'u (zero-shot) | 0.81 | 0.72 | 0.94 ± 0.00 | 0.85 ± 0.00 | 0.99 | 20% | 70% | 30 |
| 1 | Ajan, geri bildirimli | 0.01 | 0.01 | 0.05 ± 0.00 | 0.05 ± 0.00 | 0.00 | 0% | 0% | 30 |
| 1 | Rastgele arama | 0.63 | 0.63 | 0.73 ± 0.39 | 0.67 ± 0.41 | 0.93 | 32% | 58% | 50 |
| 3 | Ajan, geri bildirimli | 0.62 | 0.77 | 0.91 ± 0.00 | 0.94 ± 0.01 | 0.98 | 7% | 43% | 30 |
| 3 | Rastgele arama | 0.76 | 0.69 | 0.93 ± 0.03 | 0.86 ± 0.03 | 0.96 | 42% | 66% | 50 |
| 5 | Ajan, geri bildirimli | 0.79 | 0.71 | 0.95 ± 0.00 | 0.93 ± 0.00 | 1.00 | 50% | 70% | 30 |
| 5 | Rastgele arama | 0.78 | 0.69 | 0.94 ± 0.02 | 0.86 ± 0.03 | 0.98 | 52% | 66% | 50 |
| 10 | Ajan, geri bildirimli | 1.00 | 0.91 | 1.02 ± 0.00 | 0.95 ± 0.01 | 1.00 | 100% | 100% | 30 |
| 10 | Ajan, geri bildirimsiz | 1.00 | 0.90 | 1.00 ± 0.00 | 0.98 ± 0.00 | 1.00 | 100% | 97% | 30 |
| 10 | Rastgele arama | 0.84 | 0.72 | 0.96 ± 0.01 | 0.86 ± 0.02 | 0.99 | 80% | 70% | 50 |
| 20 | Ajan, geri bildirimli | 1.00 | 0.90 | 1.02 ± 0.00 | 0.96 ± 0.01 | 1.00 | 100% | 97% | 30 |
| 20 | Ajan, geri bildirimsiz | 1.00 | 0.96 | 1.02 ± 0.00 | 1.01 ± 0.01 | 1.00 | 100% | 97% | 30 |
| 20 | Rastgele arama | 0.92 | 0.80 | 1.00 ± 0.01 | 0.90 ± 0.02 | 1.00 | 96% | 80% | 50 |

Bütçe 10, eşli fark geri bildirimli − geri bildirimsiz (30 eşleşme, ham skor): val +0.0013 (gb önde 7, eşit 16, gbsiz önde 7); test -0.0037 (gb önde 6, eşit 18, gbsiz önde 6).

Bütçe 20, eşli fark geri bildirimli − geri bildirimsiz (30 eşleşme, ham skor): val -0.0004 (gb önde 6, eşit 9, gbsiz önde 15); test -0.0066 (gb önde 9, eşit 9, gbsiz önde 12).

Set bazında test normalize skoru, bütçe 20:

| Set | Ajan, geri bildirimli | Ajan, geri bildirimsiz | Rastgele arama |
|---|---|---|---|
| airfoil_self_noise | 1.00 | 1.00 | 0.99 |
| california_housing | 1.00 | 1.01 | 0.96 |
| concrete_strength | 1.03 | 1.00 | 1.00 |
| kin8nm | 1.00 | 1.00 | 0.97 |
| magic_telescope | 1.04 | 0.99 | 0.98 |
| phoneme | 0.99 | 0.99 | 0.96 |
| sonar | 0.51 | 0.95 | 0.07 |
| steel_plates_fault | 1.04 | 1.19 | 1.09 |
| wall_robot_navigation | 1.00 | 0.99 | 1.00 |
| yacht_hydrodynamics | 1.00 | 1.00 | 1.00 |

Zero-shot seçimleri, tek hak prompt'u: airfoil_self_noise: xgboost; california_housing: xgboost; concrete_strength: xgboost; kin8nm: xgboost; magic_telescope: xgboost; phoneme: xgboost; sonar: xgboost; steel_plates_fault: xgboost; wall_robot_navigation: xgboost; yacht_hydrodynamics: xgboost.

Zero-shot seçimleri, aynı prompt (bütçe 1): airfoil_self_noise: ridge; california_housing: ridge; concrete_strength: ridge; kin8nm: ridge; magic_telescope: logistic_regression; phoneme: logistic_regression; sonar: logistic_regression; steel_plates_fault: logistic_regression; wall_robot_navigation: logistic_regression; yacht_hydrodynamics: ridge.

### Yorum

- **10 sette düşük bütçe tablosu 4 setteki kadar net değil.** Bütçe 3 ve 5'te ajan döngüsü ile rastgele arama
  val'de neredeyse aynı (normalize 0.91–0.95'e 0.93–0.94). Set bazında bütçe 3'te ajan 4 sette, rastgele arama 6
  sette önde. Testteki fark (0.94'e 0.86) büyük ölçüde Sonar'dan geliyor. Sonar'ın test seti 42 satır, rastgele
  arama orada çok düşük alıyor. Sonar hariç bütçe 3'te ajan 0.938, rastgele arama 0.935.
- **Tek hak prompt'u güçlü bir başlangıç.** Ajan tek cevapta 10 setin hepsinde xgboost seçiyor: val 0.94, test
  0.85 (Sonar hariç 0.95). Bu setlerde xgboost varsayılanı çoğu zaman en iyiye çok yakın. Aynı prompt'la tek cevap
  ise yine çok kötü (0.05), çünkü ajan ilk adımda hep en basit modeli seçiyor.
- **Ajanın net üstünlüğü bütçe 10'da görülüyor.** 7 modelin hepsini varsayılanla denediği için 30 koşunun hepsinde
  referansın en iyi modelini buluyor ve doğru model seçiyor. Rastgele arama bunu koşuların %80'inde deniyor, %70'inde
  doğru seçiyor. Val normalize 1.02'ye 0.96, test 0.95–0.98'e 0.86. En büyük fark Kin8nm'de (SVM; ajan 1.00,
  rastgele arama 0.66).
- **Bütçe 20'de rastgele arama yaklaşıyor** (val 1.00, test 0.90; Sonar hariç 0.99). Ajanlar 1.02 / 0.96–1.01.
- **Geri bildirim yine fark yaratmadı.** Bütçe 10'da 30 eşleşmenin 18'i eşit, 6'şar galibiyet. Bütçe 20'de geri
  bildirimsiz ajan biraz önde: val'de 15'e 6, test normalize 1.01'e 0.96. Bunun sebebi de bir davranış sorunu:
  geri bildirimli ajan bütçe 20'de 30 koşunun 22'sinde aynı ayarları tekrar tekrar istedi ve döngü durduruldu
  (stuck_repeating). Ortalama 20 haktan sadece 14.7'sini kullandı. Geri bildirimsiz ajan her zaman 20 hakkı da
  kullandı.
- **Sonuç:** 10 sette ajan döngüsünün değeri "7 modeli sistemli deneyip en iyisini kesin bulmak". Bütçe bunu
  karşılayınca (8–10) hem rastgele aramadan hem tek cevaptan güvenilir şekilde daha iyi. Çok düşük bütçede
  (3–5) güçlü bir varsayılan tahmin (xgboost) ve rastgele arama ajana yakın. 4 setteki "3 hakta bile büyük fark"
  sonucu 10 sete genellenmedi.


## Grafikler

`python scripts/make_figures.py` ile yeniden üretilir.

**LLM boyutu: 0.5B ve 4B, her ayarda val/test puanı**

![LLM boyutu: 0.5B ve 4B, her ayarda val/test puanı](figures/1_llm_size.png)

**qwen3:4b ayar ablasyonu**

![qwen3:4b ayar ablasyonu](figures/2_prompt_ablation.png)

**Bütçe × yöntem (normalize skor)**

![Bütçe × yöntem (normalize skor)](figures/3_budget_method.png)

**Bütçe 10: geri bildirimli − geri bildirimsiz, set bazında eşli fark**

![Bütçe 10: geri bildirimli − geri bildirimsiz, set bazında eşli fark](figures/4_budget10_paired_diff.png)

**Her denemeden sonra o ana kadarki en iyi val skoru (bütçe 20)**

![Her denemeden sonra o ana kadarki en iyi val skoru (bütçe 20)](figures/5_best_score_curve.png)

**Davranış: eğitim sayısı ve bozuk cevaplar**

![Davranış: eğitim sayısı ve bozuk cevaplar](figures/6_behaviour.png)

**Bütçe 10: varsayılanlardan sonraki ayar denemelerinin kazancı**

![Bütçe 10: varsayılanlardan sonraki ayar denemelerinin kazancı](figures/7_tuning_gain.png)

**Zero-shot (bütçe 1), ajan döngüsü (3, 5) ve rastgele arama**

![Zero-shot (bütçe 1), ajan döngüsü (3, 5) ve rastgele arama](figures/9_zero_shot_loop.png)

**Zor ortam pilotu: geniş ayar aralığı, önce-varsayılan kapalı, bütçe 10**

![Zor ortam pilotu: geniş ayar aralığı, önce-varsayılan kapalı, bütçe 10](figures/8_hard_setting.png)

**Tam deney, 10 set: bütçeye göre zero-shot, ajan döngüsü ve rastgele arama**

![Tam deney, 10 set: bütçeye göre zero-shot, ajan döngüsü ve rastgele arama](figures/10_full_budget.png)

**Tam deney, bütçe 10: set bazında test normalize skoru**

![Tam deney, bütçe 10: set bazında test normalize skoru](figures/11_full_datasets_b10.png)


## Yorum

- **0.5B ajan olarak çalışmıyor.** 1-3 eğitimden sonra bozuk cevap üretiyor: araç çağrısı yerine
  "(train_model, {})" ya da sonuç tablosunu geri yazmak gibi. Döngü bu yüzden duruyor ve hep ilk denediği
  model olan ExtraTrees'te kalıyor. Bu yüzden ayarları değiştirmek 0.5B'de hiçbir şeyi değiştirmedi. Puanları
  da şanstan geliyor, çünkü ExtraTrees bazı setlerde zaten en iyi model.
- **qwen3:4b-instruct gerçekten ajan gibi davranıyor:** 16-20 eğitim yapıyor ve neredeyse hiç bozuk cevap vermiyor.
- **En büyük etki "önce varsayılan" kuralının.** Bu kural olmadan modelleri kötü ayarlarla deneyip doğru modeli
  eliyordu. Val puanı 0.47'den 1.0'a çıktı.
- **Gerekçe ve overfit ipuçları** test puanını biraz artırdı (0.66'dan 0.80'e).
- **İpuçlarını kaldırmak** testte neredeyse fark yaratmadı (0.78). Ama ajanın gerekçelerinde "sadeleştir"
  oranı %88'den %30'a düştü.
- **Kapasite eşiği:** Agentic döngünün işe yaraması için LLM'in belli bir kapasitenin üstünde olması gerekiyor.
  0.5B bu eşiğin altında, 4B üstünde.

## Uyarılar

- Her ayar tek seed (0) ve 4 veri setiyle ölçüldü: Sonar, Phoneme, Concrete, Kin8nm. Bütçe 20.
  Farkların kesin olması için birkaç seed daha gerekir.
- Sonar'ın test seti 42 satır, yani test puanı çok gürültülü.
- Bütün puanlar bugünkü kurallarla hesaplandı: en iyiyi geçen sonuç 1.0 alıyor, diğerleri kademeli.
- Geçersiz işaretli koşular (`valid = False`) tablolara alınmadı.
