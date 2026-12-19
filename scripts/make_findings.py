"""Write results/FINDINGS.md: the settings comparison table (from results/experiments.csv) and its reading.

The tables are regenerated from the CSV each time; the interpretation text below is
written by hand and should be updated when new experiments change the picture.
Usage: python scripts/make_findings.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from automl_agent.experiments.table import TABLE_PATH  # noqa: E402

RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "FINDINGS.md"

# (setting label, 0.5B tag, qwen3 tag)
SETTINGS = [
    ("Temel (kural yok)", "0.5b-baseline", "qwen3-baseline"),
    ("+ önce varsayılan", "0.5b-defaults-first", "qwen3-defaults-first"),
    ("+ gerekçe + overfit ipucu", "0.5b-reason-hints", "qwen3-reason-hints"),
    ("+ gerekçe, ipucu yok", "0.5b-no-hints", "qwen3-no-hints"),
]

LOOP_VALUE = [
    ("Ajan, geri bildirimli (gerekçe + ipucu)", "qwen3-reason-hints"),
    ("Ajan, geri bildirimli (ipucu yok)", "qwen3-no-hints"),
    ("Ajan, geri bildirimsiz (skorları hiç görmüyor)", "qwen3-no-feedback"),
    ("Rastgele arama (5 seed ortalaması)", "random-search"),
]

LOOP_READING = """### Yorum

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
"""

BUDGET_READING = """### Yorum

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
"""

READING = """## Yorum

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
"""


def _trainings(run: str) -> int:
    steps = RUNS / run / "steps.jsonl"
    if not steps.exists():
        return 0
    return sum(1 for line in steps.read_text(encoding="utf-8").splitlines()
               if (json.loads(line).get("result") or {}).get("budget_used"))


def _fmt(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:.2f}"


BUDGET_METHODS = [("Ajan, geri bildirimli", "qwen3-no-hints"), ("Ajan, geri bildirimsiz", "qwen3-no-feedback"),
                  ("Rastgele arama (5 seed)", "random-search")]


def budget_section(d: pd.DataFrame) -> list[str]:
    d = d[d["tag"].isin([t for _, t in BUDGET_METHODS])]
    if d.empty:
        return []
    g = d.groupby(["budget", "tag"]).agg(val=("val_points", "mean"), test=("test_points", "mean"),
                                         vn=("val_normalized", "mean"), tn=("test_normalized", "mean"),
                                         models=("n_models_tried", "mean"), tried=("tried_ref_best", "mean"),
                                         chose=("chose_correct_model", "mean"), n=("run", "count"))
    lines = ["", "## Bütçe × yöntem", "",
             "qwen3:4b-instruct, 4 set. \"Model\" = denenen farklı model sayısı (7 üzerinden). \"En iyiyi denedi\" = "
             "referansın en iyi modelini en az bir kez denediği koşuların oranı. \"Doğru seçti\" = seçtiği modelin "
             "doğru model listesinde olduğu koşuların oranı.", "",
             "| Bütçe | Yöntem | Val puanı | Test puanı | Val normalize | Test normalize | Model | En iyiyi denedi "
             "| Doğru seçti | Koşu |", "|---|---|---|---|---|---|---|---|---|---|"]
    for budget in sorted(d["budget"].unique()):
        for label, tag in BUDGET_METHODS:
            if (budget, tag) in g.index:
                r = g.loc[(budget, tag)]
                lines.append(f"| {budget} | {label} | {_fmt(r.val)} | {_fmt(r.test)} | {_fmt(r.vn)} | {_fmt(r.tn)} "
                             f"| {r.models:.1f} | {r.tried:.0%} | {r.chose:.0%} | {int(r.n)} |")
    return lines + ["", BUDGET_READING]


def _after_defaults(run: str) -> dict:
    """What a run did with the runs left after each model had its first (default) run.

    Returns tuning runs (a model already tried), new-model runs, and the best val before/after."""
    steps = RUNS / run / "steps.jsonl"
    seen, best_before, best_after, tune, new = set(), None, None, 0, 0
    for line in steps.read_text(encoding="utf-8").splitlines():
        r = json.loads(line).get("result") or {}
        if not r.get("budget_used"):
            continue
        all_tried = len(seen) == 7
        if all_tried:
            tune += r["model"] in seen
            best_after = max(best_after or -1e9, r["val_score"])
        else:
            new += r["model"] not in seen
            best_before = max(best_before or -1e9, r["val_score"])
        seen.add(r["model"])
    return {"tune": tune, "best_before": best_before, "best_after": best_after,
            "improved": best_after is not None and best_before is not None and best_after > best_before}


def feedback_section(d: pd.DataFrame) -> list[str]:
    """Budget 10: feedback vs no-feedback agent, paired by dataset and LLM seed, uncapped scores."""
    d = d[(d["budget"] == 10) & d["tag"].isin(["qwen3-no-hints", "qwen3-no-feedback"])].copy()
    if d.empty:
        return []
    d["method"] = d["tag"].map({"qwen3-no-hints": "fb", "qwen3-no-feedback": "nofb"})
    extra = d["run"].map(_after_defaults)
    d["tune"] = extra.map(lambda x: x["tune"])
    d["improved"] = extra.map(lambda x: x["improved"])
    p = d.pivot_table(index=["dataset", "llm_seed"], columns="method",
                      values=["val_score", "test_score", "val_normalized", "test_normalized"])
    p = p.dropna()
    diff = pd.DataFrame({k: p[(k, "fb")] - p[(k, "nofb")] for k in
                         ("val_score", "test_score", "val_normalized", "test_normalized")})
    lines = ["", "## Bütçe 10: geri bildirim az da olsa fark ediyor mu?", "",
             "qwen3:4b-instruct, bütçe 10, \"önce varsayılan\" açık, sıcaklık 0.7, 3 LLM seed'i (0, 1, 2); iki ajan da "
             "aynı ayarlarla. Puan tavanı olmasın diye ham skorlar ve normalize skor kullanıldı. Fark = geri "
             "bildirimli − geri bildirimsiz, aynı set ve aynı seed eşleştirildi.", "",
             "| Set | Val (gb / gbsiz) | Test (gb / gbsiz) | Val farkı ort. ± sapma | Test farkı ort. ± sapma "
             "| Eşleşme |", "|---|---|---|---|---|---|"]
    for ds in sorted(p.index.get_level_values(0).unique()):
        q, f = p.loc[ds], diff.loc[ds]
        lines.append(f"| {ds} | {q[('val_score', 'fb')].mean():.4f} / {q[('val_score', 'nofb')].mean():.4f} "
                     f"| {q[('test_score', 'fb')].mean():.4f} / {q[('test_score', 'nofb')].mean():.4f} "
                     f"| {f['val_score'].mean():+.4f} ± {f['val_score'].std(ddof=0):.4f} "
                     f"| {f['test_score'].mean():+.4f} ± {f['test_score'].std(ddof=0):.4f} | {len(f)} |")
    lines += ["", f"Tüm eşleşmeler ({len(diff)}): val normalize farkı {diff['val_normalized'].mean():+.3f} "
              f"(gb önde: {(diff['val_score'] > 0).sum()}, eşit: {(diff['val_score'] == 0).sum()}, "
              f"gbsiz önde: {(diff['val_score'] < 0).sum()}); test normalize farkı {diff['test_normalized'].mean():+.3f} "
              f"(gb önde: {(diff['test_score'] > 0).sum()}, eşit: {(diff['test_score'] == 0).sum()}, "
              f"gbsiz önde: {(diff['test_score'] < 0).sum()}).", "",
              "7 varsayılan denemeden sonra kalan haklar:", "",
              "| Yöntem | Ayar denemesi (koşu başına, 3 üzerinden) | En iyi val'i iyileştirdiği koşular |", "|---|---|---|"]
    for m, label in (("fb", "Geri bildirimli"), ("nofb", "Geri bildirimsiz")):
        x = d[d["method"] == m]
        lines.append(f"| {label} | {x['tune'].mean():.1f} | {int(x['improved'].sum())} / {len(x)} |")
    return lines + ["", FEEDBACK_READING]


MAIN_CONCLUSIONS = """## Ana çıkarımlar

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
"""


SMALL = [("small-agent", "Ajan (aynı prompt)"), ("one-shot", "Ajan, \"tek hakkın var\" prompt'u (adil zero-shot)"),
         ("small-random", "Rastgele arama")]


def small_section(d: pd.DataFrame) -> list[str]:
    """Zero-shot (budget 1) vs agentic loop (budget 3, 5) vs random search, same default prompt."""
    d = d[d["tag"].isin([t for t, _ in SMALL])].copy()
    if d.empty:
        return []
    g = d.groupby(["budget", "tag"]).agg(val=("val_points", "mean"), test=("test_points", "mean"),
                                         vn=("val_normalized", "mean"), tn=("test_normalized", "mean"),
                                         tried=("tried_ref_best", "mean"), chose=("chose_correct_model", "mean"),
                                         n=("run", "count"))
    lines = ["", "## Zero-shot, ajan döngüsü ve rastgele arama (bütçe 1, 3, 5)", "",
             "Aynı varsayılan system prompt. Bütçe 1 = zero-shot: ajan tek bir cevap veriyor (\"önce varsayılan\" "
             "kuralı açık olduğundan bu fiilen bir model seçimi), o model eğitilip test ediliyor. Bütçe 3 ve 5 = "
             "döngü: sonuçları görüp bir sonraki denemeyi seçiyor. Ajan: sıcaklık 0.7, 3 LLM seed'i; rastgele arama: "
             "5 seed. 4 set.", "",
             "| Bütçe | Yöntem | Val puanı | Test puanı | Val normalize | Test normalize | En iyi modeli denedi "
             "| Doğru seçti | Koşu |", "|---|---|---|---|---|---|---|---|---|"]
    for budget in sorted(d["budget"].unique()):
        for tag, label in SMALL:
            if (budget, tag) in g.index:
                r = g.loc[(budget, tag)]
                name = label + (" = zero-shot" if budget == 1 and tag == "small-agent" else "")
                lines.append(f"| {budget} | {name} | {_fmt(r.val)} | {_fmt(r.test)} | {_fmt(r.vn)} | {_fmt(r.tn)} "
                             f"| {r.tried:.0%} | {r.chose:.0%} | {int(r.n)} |")
    a = d[d["tag"] == "small-agent"]
    per = a.pivot_table(index="dataset", columns="budget", values="test_normalized", aggfunc="mean")
    lines += ["", "Ajanın test normalize skoru, set bazında:", "",
              "| Set | " + " | ".join(f"Bütçe {b}" for b in per.columns) + " |", "|---" * (len(per.columns) + 1) + "|"]
    for ds, row in per.iterrows():
        lines.append(f"| {ds} | " + " | ".join(_fmt(v) for v in row) + " |")
    first = a[a["budget"] == 1].groupby("dataset")["chosen_model"].agg(lambda x: ", ".join(sorted(set(x))))
    lines += ["", "Zero-shot cevapları (bütçe 1'de seçilen model): "
              + "; ".join(f"{ds}: {m}" for ds, m in first.items()) + "."]
    return lines + ["", SMALL_READING]


SMALL_READING = """### Yorum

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
"""


HARD = [("hard-feedback", "Ajan, geri bildirimli"), ("hard-no-feedback", "Ajan, geri bildirimsiz"),
        ("hard-random", "Rastgele arama")]


def _mean_try(run: str) -> float:
    """Mean val score of the run's trainings: how good the chosen configs were on average."""
    vals = [r["val_score"] for line in (RUNS / run / "steps.jsonl").read_text(encoding="utf-8").splitlines()
            if (r := json.loads(line).get("result") or {}).get("budget_used")]
    return sum(vals) / len(vals) if vals else float("nan")


def hard_section(d: pd.DataFrame) -> list[str]:
    """Pilot: wide search space, defaults-first off, budget 10. Feedback vs no-feedback (paired) and random."""
    d = d[d["tag"].isin([t for t, _ in HARD])].copy()
    if d.empty:
        return []
    d["mean_try"] = d["run"].map(_mean_try)
    lines = ["", "## Zor ortam pilotu: geniş ayar aralığı, \"önce varsayılan\" kapalı", "",
             "qwen3:4b-instruct, bütçe 10, ayar seçeneklerine uç/kötü değerler eklendi (`--search-space wide`), "
             "ajan ilk denemeden itibaren ayarları kendi seçiyor. Ajanlar: sıcaklık 0.7, 2 LLM seed'i; rastgele "
             "arama: aynı geniş katalog, 5 seed. Ham skorlar (tavansız).", "",
             "| Set | Yöntem | Val | Test | Ortalama deneme val'i | Denenen model | Koşu |", "|---|---|---|---|---|---|---|"]
    g = d.groupby(["dataset", "tag"]).agg(val=("val_score", "mean"), test=("test_score", "mean"),
                                          tr=("mean_try", "mean"), m=("n_models_tried", "mean"), n=("run", "count"))
    for ds in sorted(d["dataset"].unique()):
        for tag, label in HARD:
            if (ds, tag) in g.index:
                r = g.loc[(ds, tag)]
                lines.append(f"| {ds} | {label} | {r.val:.4f} | {r.test:.4f} | {r.tr:.4f} | {r.m:.1f} | {int(r.n)} |")
    a = d[d["tag"].isin(["hard-feedback", "hard-no-feedback"])]
    p = a.pivot_table(index=["dataset", "llm_seed"], columns="tag",
                      values=["val_score", "test_score", "val_normalized", "test_normalized", "mean_try"]).dropna()
    if len(p):
        diff = pd.DataFrame({k: p[(k, "hard-feedback")] - p[(k, "hard-no-feedback")]
                             for k in ("val_score", "test_score", "val_normalized", "test_normalized", "mean_try")})
        lines += ["", f"Eşli fark, geri bildirimli − geri bildirimsiz ({len(diff)} eşleşme): "
                  f"val {diff['val_score'].mean():+.4f} (gb önde {(diff['val_score'] > 0).sum()}, "
                  f"eşit {(diff['val_score'] == 0).sum()}, gbsiz önde {(diff['val_score'] < 0).sum()}); "
                  f"test {diff['test_score'].mean():+.4f} (gb önde {(diff['test_score'] > 0).sum()}, "
                  f"eşit {(diff['test_score'] == 0).sum()}, gbsiz önde {(diff['test_score'] < 0).sum()}); "
                  f"ortalama deneme val'i {diff['mean_try'].mean():+.4f}."]
    gm = d.groupby("tag")[["val_normalized", "test_normalized"]].mean()
    lines += ["", "Normalize skor ortalaması (1 = referansın en iyi varsayılanı): "
              + "; ".join(f"{label} val {gm.loc[t, 'val_normalized']:.3f} / test {gm.loc[t, 'test_normalized']:.3f}"
                          for t, label in HARD if t in gm.index) + "."]
    return lines + ["", HARD_READING]


HARD_READING = """### Yorum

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
"""


FEEDBACK_READING = """### Yorum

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
"""


FULL = [("full-one-shot", "Ajan, tek hak prompt'u (zero-shot)"), ("full-agent", "Ajan, geri bildirimli"),
        ("full-no-feedback", "Ajan, geri bildirimsiz"), ("full-random", "Rastgele arama")]


def _rep(d: pd.DataFrame) -> pd.Series:
    """Repetition id: the random-search seed from the run name, else the LLM seed."""
    return d["run"].str.extract(r"_random(\d+)")[0].astype(float).fillna(d["llm_seed"]).fillna(0).astype(int)


def full_section(d: pd.DataFrame) -> list[str]:
    """The full experiment: all 10 datasets, budgets 1-20, agents x3 LLM seeds, random search x5 seeds."""
    d = d[d["tag"].isin([t for t, _ in FULL])].copy()
    if d.empty:
        return []
    d["rep"] = _rep(d)
    n_ds = d["dataset"].nunique()
    lines = ["", f"## Tam deney: {n_ds} veri seti", "",
             "Varsayılan ayarlar (önce varsayılan açık, gerekçe alanı, ipucu yok), qwen3:4b-instruct, sıcaklık 0.7. "
             "Ajanlar 3 LLM seed'i, rastgele arama 5 seed. Bütçe 1'de geri bildirimli ajan = aynı prompt'la "
             "zero-shot. Normalize skor: 1 = referansın en iyi varsayılan modeli. ± = seed'ler arası sapma "
             "(önce her seed için setlerin ortalaması alınıyor).", "",
             "| Bütçe | Yöntem | Val puanı | Test puanı | Val normalize | Test normalize | Test normalize medyan "
             "| En iyiyi denedi | Doğru seçti | Koşu |", "|---|---|---|---|---|---|---|---|---|---|"]
    for budget in sorted(d["budget"].unique()):
        for tag, label in FULL:
            x = d[(d["tag"] == tag) & (d["budget"] == budget)]
            if x.empty:
                continue
            per_rep = x.groupby("rep")[["val_normalized", "test_normalized"]].mean()
            sd = lambda c: f" ± {per_rep[c].std():.2f}" if len(per_rep) > 1 else ""
            lines.append(f"| {budget} | {label} | {_fmt(x.val_points.mean())} | {_fmt(x.test_points.mean())} "
                         f"| {_fmt(x.val_normalized.mean())}{sd('val_normalized')} "
                         f"| {_fmt(x.test_normalized.mean())}{sd('test_normalized')} "
                         f"| {_fmt(x.test_normalized.median())} | {x.tried_ref_best.mean():.0%} "
                         f"| {x.chose_correct_model.mean():.0%} | {len(x)} |")
    # paired feedback vs no feedback
    for budget in (10, 20):
        a = d[(d["tag"] == "full-agent") & (d["budget"] == budget)].set_index(["dataset", "llm_seed"])
        b = d[(d["tag"] == "full-no-feedback") & (d["budget"] == budget)].set_index(["dataset", "llm_seed"])
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        parts = []
        for split in ("val", "test"):
            diff = a.loc[common, f"{split}_score"] - b.loc[common, f"{split}_score"]
            parts.append(f"{split} {diff.mean():+.4f} (gb önde {(diff > 1e-9).sum()}, eşit {(diff.abs() <= 1e-9).sum()}, "
                         f"gbsiz önde {(diff < -1e-9).sum()})")
        lines += ["", f"Bütçe {budget}, eşli fark geri bildirimli − geri bildirimsiz ({len(common)} eşleşme, ham skor): "
                  + "; ".join(parts) + "."]
    # per dataset at the largest budget present for the agents
    top = int(d[d["tag"] == "full-agent"]["budget"].max())
    per = d[d["budget"] == top].pivot_table(index="dataset", columns="tag", values="test_normalized", aggfunc="mean")
    cols = [(t, l) for t, l in FULL if t in per.columns]
    lines += ["", f"Set bazında test normalize skoru, bütçe {top}:", "",
              "| Set | " + " | ".join(l for _, l in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for ds, row in per.iterrows():
        lines.append(f"| {ds} | " + " | ".join(_fmt(row[t]) for t, _ in cols) + " |")
    one = d[d["tag"] == "full-one-shot"].groupby("dataset")["chosen_model"].agg(lambda x: ", ".join(sorted(set(x))))
    zero = d[(d["tag"] == "full-agent") & (d["budget"] == 1)].groupby("dataset")["chosen_model"].agg(
        lambda x: ", ".join(sorted(set(x))))
    lines += ["", "Zero-shot seçimleri, tek hak prompt'u: " + "; ".join(f"{k}: {v}" for k, v in one.items()) + ".",
              "", "Zero-shot seçimleri, aynı prompt (bütçe 1): " + "; ".join(f"{k}: {v}" for k, v in zero.items()) + "."]
    return lines + ["", FULL_READING]


FULL_READING = """### Yorum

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
"""


FIGURES = [
    ("1_llm_size.png", "LLM boyutu: 0.5B ve 4B, her ayarda val/test puanı"),
    ("2_prompt_ablation.png", "qwen3:4b ayar ablasyonu"),
    ("3_budget_method.png", "Bütçe × yöntem (normalize skor)"),
    ("4_budget10_paired_diff.png", "Bütçe 10: geri bildirimli − geri bildirimsiz, set bazında eşli fark"),
    ("5_best_score_curve.png", "Her denemeden sonra o ana kadarki en iyi val skoru (bütçe 20)"),
    ("6_behaviour.png", "Davranış: eğitim sayısı ve bozuk cevaplar"),
    ("7_tuning_gain.png", "Bütçe 10: varsayılanlardan sonraki ayar denemelerinin kazancı"),
    ("9_zero_shot_loop.png", "Zero-shot (bütçe 1), ajan döngüsü (3, 5) ve rastgele arama"),
    ("8_hard_setting.png", "Zor ortam pilotu: geniş ayar aralığı, önce-varsayılan kapalı, bütçe 10"),
    ("10_full_budget.png", "Tam deney, 10 set: bütçeye göre zero-shot, ajan döngüsü ve rastgele arama"),
    ("11_full_datasets_b10.png", "Tam deney, bütçe 10: set bazında test normalize skoru"),
]


def main() -> None:
    d = pd.read_csv(TABLE_PATH)
    d = d[d["valid"]].copy()
    d["trainings"] = d["run"].map(_trainings)
    d_all = d
    d = d[(d["budget"] == 20) & (d["search_space"] == "default")]  # settings/loop sections: budget-20 runs
    g = d.groupby("tag").agg(prompt=("system_prompt", "first"), n=("run", "count"), val=("val_points", "mean"),
                             test=("test_points", "mean"), trainings=("trainings", "mean"),
                             invalid=("invalid_replies", "mean"))

    def cell(tag: str, *cols: str) -> str:
        return " / ".join(_fmt(g.loc[tag, c]) for c in cols) if tag in g.index else "–"

    lines = ["# Bulgular: ayarlar değişince val ve test puanı nasıl değişiyor?", "",
             "Bu dosya `scripts/make_findings.py` ile `results/experiments.csv` tablosundan üretiliyor.",
             "Puanlar 4 setin ortalaması, 1.0 en iyi.", "", MAIN_CONCLUSIONS, "",
             "## Puanlar (val / test)", "",
             "| Ayar | Prompt | 0.5B | qwen3:4b-instruct |", "|---|---|---|---|"]
    for label, small, big in SETTINGS:
        prompt = g.loc[big, "prompt"] if big in g.index else "–"
        lines.append(f"| {label} | {prompt} | {cell(small, 'val', 'test')} | {cell(big, 'val', 'test')} |")
    lines += ["", "## Koşu başına davranış (eğitim sayısı / bozuk cevap)", "",
              "| Ayar | 0.5B | qwen3:4b-instruct |", "|---|---|---|"]
    for label, small, big in SETTINGS:
        lines.append(f"| {label} | {cell(small, 'trainings', 'invalid')} | {cell(big, 'trainings', 'invalid')} |")
    lines += ["", "## Veri seti bazında test puanı", ""]
    per = d.pivot_table(index="tag", columns="dataset", values="test_points", aggfunc="mean")
    order = [t for pair in SETTINGS for t in pair[1:] if t in per.index]
    per = per.loc[order]
    lines += ["| Deney | " + " | ".join(per.columns) + " |", "|---" * (len(per.columns) + 1) + "|"]
    for tag, row in per.iterrows():
        lines.append(f"| {tag} | " + " | ".join(_fmt(v) for v in row) + " |")
    lines += ["", "## Döngü işe yarıyor mu? Geri bildirimli ajan, geri bildirimsiz ajan, rastgele arama", "",
              "qwen3:4b-instruct, bütçe 20, aynı 4 set. Normalize skor: 1 = referansın en iyisi, "
              "0 = referansın en kötüsü; 1'in üstü referansı geçmek demek.", "",
              "| Yöntem | Val puanı | Test puanı | Val normalize | Test normalize | Koşu |", "|---|---|---|---|---|---|"]
    h = d.groupby("tag").agg(val=("val_points", "mean"), test=("test_points", "mean"),
                             vn=("val_normalized", "mean"), tn=("test_normalized", "mean"), n=("run", "count"))
    for label, tag in LOOP_VALUE:
        if tag in h.index:
            r = h.loc[tag]
            lines.append(f"| {label} | {_fmt(r.val)} | {_fmt(r.test)} | {_fmt(r.vn)} | {_fmt(r.tn)} | {int(r.n)} |")
    lines += ["", LOOP_READING]
    lines += budget_section(d_all)
    lines += feedback_section(d_all)
    lines += hard_section(d_all)
    lines += small_section(d_all)
    lines += full_section(d_all)
    lines += ["", "## Grafikler", "", "`python scripts/make_figures.py` ile yeniden üretilir.", ""]
    for f, cap in FIGURES:
        if (ROOT / "results" / "figures" / f).exists():
            lines += [f"**{cap}**", "", f"![{cap}](figures/{f})", ""]
    lines += ["", READING]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
