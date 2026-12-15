# Bulgular: ayarlar değişince val ve test puanı nasıl değişiyor?

Bu dosya `scripts/make_findings.py` ile `results/experiments.csv` tablosundan üretiliyor.
Puanlar 4 setin ortalaması, 1.0 en iyi.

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

| Deney | concrete_strength | kin8nm | phoneme | sonar |
|---|---|---|---|---|
| 0.5b-baseline | 0.50 | 0.13 | 0.75 | 0.21 |
| qwen3-baseline | 1.00 | 0.19 | 0.50 | 1.00 |
| 0.5b-defaults-first | 0.50 | 0.14 | 1.00 | 0.21 |
| qwen3-defaults-first | 1.00 | 1.00 | 0.50 | 0.13 |
| 0.5b-reason-hints | 0.50 | 0.14 | 1.00 | 0.21 |
| qwen3-reason-hints | 1.00 | 1.00 | 1.00 | 0.21 |
| 0.5b-no-hints | 0.50 | 0.14 | 1.00 | 0.21 |
| qwen3-no-hints | 1.00 | 1.00 | 1.00 | 0.13 |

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
