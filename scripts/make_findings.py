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


FIGURES = [
    ("1_llm_boyutu.png", "LLM boyutu: 0.5B ve 4B, her ayarda val/test puanı"),
    ("2_ayar_ablasyonu.png", "qwen3:4b ayar ablasyonu"),
    ("3_butce_yontem.png", "Bütçe × yöntem (normalize skor)"),
    ("4_butce10_esli_fark.png", "Bütçe 10: geri bildirimli − geri bildirimsiz, set bazında eşli fark"),
    ("5_en_iyi_skor_egrisi.png", "Her denemeden sonra o ana kadarki en iyi val skoru (bütçe 20)"),
    ("6_davranis.png", "Davranış: eğitim sayısı ve bozuk cevaplar"),
    ("7_ayar_kazanci.png", "Bütçe 10: varsayılanlardan sonraki ayar denemelerinin kazancı"),
]


def main() -> None:
    d = pd.read_csv(TABLE_PATH)
    d = d[d["valid"]].copy()
    d["trainings"] = d["run"].map(_trainings)
    d_all = d
    d = d[d["budget"] == 20]  # the settings and loop sections compare budget-20 runs
    g = d.groupby("tag").agg(prompt=("system_prompt", "first"), n=("run", "count"), val=("val_points", "mean"),
                             test=("test_points", "mean"), trainings=("trainings", "mean"),
                             invalid=("invalid_replies", "mean"))

    def cell(tag: str, *cols: str) -> str:
        return " / ".join(_fmt(g.loc[tag, c]) for c in cols) if tag in g.index else "–"

    lines = ["# Bulgular: ayarlar değişince val ve test puanı nasıl değişiyor?", "",
             "Bu dosya `scripts/make_findings.py` ile `results/experiments.csv` tablosundan üretiliyor.",
             "Puanlar 4 setin ortalaması, 1.0 en iyi.", "",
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
    lines += ["", "## Grafikler", "", "`python scripts/make_figures.py` ile yeniden üretilir.", ""]
    for f, cap in FIGURES:
        if (ROOT / "results" / "figures" / f).exists():
            lines += [f"**{cap}**", "", f"![{cap}](figures/{f})", ""]
    lines += ["", READING]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
