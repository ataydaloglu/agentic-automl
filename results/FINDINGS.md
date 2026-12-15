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
