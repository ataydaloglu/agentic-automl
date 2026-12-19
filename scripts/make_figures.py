"""Write the experiment figures to results/figures/*.png (from results/experiments.csv and run logs).

Usage: python scripts/make_figures.py
FINDINGS.md links these files; run make_findings.py after this to refresh the tables too.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from automl_agent.experiments.table import TABLE_PATH  # noqa: E402
from automl_agent.reference import load_reference  # noqa: E402
from make_findings import RUNS, SETTINGS, _after_defaults, _trainings  # noqa: E402

FIG = ROOT / "results" / "figures"
DATASETS = ["sonar", "phoneme", "concrete_strength", "kin8nm"]
DS_LABEL = {"sonar": "Sonar", "phoneme": "Phoneme", "concrete_strength": "Concrete", "kin8nm": "Kin8nm"}
METHODS = [("qwen3-no-hints", "Ajan, geri bildirimli", "#2563eb"),
           ("qwen3-no-feedback", "Ajan, geri bildirimsiz", "#f59e0b"),
           ("random-search", "Rastgele arama", "#6b7280")]
LLM_COLOR = {"0.5B": "#a855f7", "qwen3:4b": "#2563eb"}
SPLIT_ALPHA = {"val": 1.0, "test": 0.55}

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})


def load() -> pd.DataFrame:
    d = pd.read_csv(TABLE_PATH)
    d = d[d["valid"]].copy()
    d["search_space"] = d.get("search_space", "default")
    d["search_space"] = d["search_space"].fillna("default")
    rs = d["run"].str.extract(r"_random(\d+)$")[0].astype(float)
    d["rep"] = rs.fillna(d["llm_seed"]).fillna(0).astype(int)  # repetition: search seed or LLM seed
    return d


# English labels for the report (python scripts/make_figures.py --lang en): every text of a figure is
# rewritten with these substring replacements just before saving, longest first.
EN = [
    ("LLM boyutu: 0.5B ajan olamıyor, 4B oluyor (bütçe 20)", "LLM size: 0.5B cannot act as an agent, 4B can (budget 20)"),
    ('qwen3:4b ayar ablasyonu: en büyük etki "önce varsayılan" kuralından',
     "qwen3:4b prompt ablation: the defaults-first rule has the largest effect"),
    ("Bütçe × yöntem: iki ajan birbirine yakın, rastgele arama hep geride (hata çubuğu = seed sapması)",
     "Budget × method: the two agents are close, random search stays behind (error bars = seed sd)"),
    ("Bütçe 10, eşli fark (nokta = seed, elmas = ortalama ± sapma): sıfırın etrafında",
     "Budget 10, paired difference (dots = seeds, diamond = mean ± sd): around zero"),
    ("En iyi skor eğrisi, bütçe 20 (gölge: rastgele aramanın 5 seed aralığı)",
     "Best score so far, budget 20 (shade: random search range over 5 seeds)"),
    ("Davranış: 0.5B 1-3 eğitimden sonra bozuk cevaplara takılıyor, 4B bütçeyi kullanıyor",
     "Behaviour: 0.5B gets stuck on invalid replies after 1-3 trainings, 4B uses the budget"),
    ("Bütçe 10: 7 varsayılandan sonraki 3 ayar denemesinin kazancı (3 seed)",
     "Budget 10: gain of the 3 tuning runs after the 7 defaults (3 seeds)"),
    ('Zor ortam pilotu: geniş ayar aralığı, "önce varsayılan" kapalı, bütçe 10',
     "Hard setting: wide search space, defaults-first off, budget 10"),
    ("Zero-shot (tek cevap) → ajan döngüsü (3, 5 hak) → rastgele arama",
     "Zero-shot (one answer) → agent loop (3, 5 runs) → random search"),
    ("Ortalama puan (4 set, 1 = en iyi)", "Mean tier points (4 datasets, 1 = best)"),
    ("Ortalama puan (4 set)", "Mean tier points (4 datasets)"),
    ("Normalize skor (1 = referansın en iyisi)", "Normalized score (1 = reference best)"),
    ("1 = referansın en iyisi (hata çubuğu = seed sapması)", "Normalized (1 = reference best; error bars = seed sd)"),
    ("1 = referansın en iyi varsayılanı (noktalar = seed)", "Normalized (1 = best default; dots = seeds)"),
    ("Geri bildirimli − geri bildirimsiz", "Feedback − no feedback"),
    ("Deneme sayısı (kesikli dikey çizgi: 7 varsayılan bitti)", "Training run (dotted line: 7 defaults done)"),
    ("O ana kadarki en iyi val skoru", "Best validation score so far"),
    ("Val kazancı (ayar − en iyi varsayılan)", "Validation gain (tuned − best default)"),
    ("Koşu başına eğitim (bütçe 20)", "Trainings per run (budget 20)"),
    ("Koşu başına bozuk cevap", "Invalid replies per run"),
    ("Bütçe (eğitim hakkı)", "Budget (training runs)"),
    ("referansın\nen iyisi", "reference\nbest"),
    ("referans\n", "reference\n"),
    ('Ajan, "tek hakkın var" prompt\'u', "Agent, one-shot prompt"),
    ("Ajan (bütçe 1 = zero-shot)", "Agent (budget 1 = zero-shot)"),
    ("Ajan, geri bildirimli", "Agent, feedback"),
    ("Ajan, geri bildirimsiz", "Agent, no feedback"),
    ("Rastgele arama", "Random search"),
    (" seed ort.", " seeds, mean"),
    ("Temel (kural yok)", "Baseline (no rules)"),
    ("+ önce varsayılan", "+ defaults first"),
    ("+ gerekçe + overfit ipucu", "+ reason + overfit hints"),
    ("+ gerekçe, ipucu yok", "+ reason, no hints"),
    (" puanı", " points"),
    (", normalize skor", ", normalized score"),
    (" skoru farkı", " score difference"),
]
LANG = "en"


def _en(text: str) -> str:
    for a, b in EN:
        text = text.replace(a, b)
    return text


def _to_english(fig) -> None:
    for ax in fig.axes:  # tick labels are redrawn from the axis formatter, so set them on the axis
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, matplotlib.ticker.FixedFormatter):
                axis.set_major_formatter(matplotlib.ticker.FixedFormatter([_en(s) for s in fmt.seq]))
    for t in fig.findobj(matplotlib.text.Text):
        t.set_text(_en(t.get_text()))


def save(fig, name: str) -> None:
    if LANG == "en":
        _to_english(fig)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / name}")


def bars(ax, groups, series, width=0.18):
    """series: list of (label, values, color, alpha, hatch)."""
    x = np.arange(len(groups))
    k = len(series)
    for i, (label, vals, color, alpha, hatch) in enumerate(series):
        b = ax.bar(x + (i - (k - 1) / 2) * width, vals, width, label=label, color=color, alpha=alpha,
                   hatch=hatch, edgecolor="white")
        ax.bar_label(b, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(x, [_en(g) if LANG == "en" else g for g in groups])


def fig_llm_size(d20):
    m = d20.groupby("tag")[["val_points", "test_points"]].mean()
    labels = [s[0] for s in SETTINGS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        col = f"{split}_points"
        bars(ax, labels, [("0.5B", [m.loc[s, col] if s in m.index else np.nan for _, s, _ in SETTINGS],
                           LLM_COLOR["0.5B"], 1, None),
                          ("qwen3:4b", [m.loc[b, col] if b in m.index else np.nan for _, _, b in SETTINGS],
                           LLM_COLOR["qwen3:4b"], 1, None)], width=0.35)
        ax.set_title(f"{split.capitalize()} puanı")
        ax.set_ylim(0, 1.12)
        ax.tick_params(axis="x", labelsize=8, rotation=12)
    axes[0].set_ylabel("Ortalama puan (4 set, 1 = en iyi)")
    axes[0].legend(loc="upper left")
    fig.suptitle("LLM boyutu: 0.5B ajan olamıyor, 4B oluyor (bütçe 20)")
    save(fig, "1_llm_size.png")


def fig_ablation(d20):
    m = d20.groupby("tag")[["val_points", "test_points"]].mean()
    tags = [b for _, _, b in SETTINGS]
    labels = [s[0] for s in SETTINGS]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars(ax, labels, [("Val", [m.loc[t, "val_points"] for t in tags], LLM_COLOR["qwen3:4b"], 1, None),
                      ("Test", [m.loc[t, "test_points"] for t in tags], LLM_COLOR["qwen3:4b"], 0.45, "//")],
         width=0.35)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Ortalama puan (4 set)")
    ax.legend(loc="upper left")
    ax.set_title("qwen3:4b ayar ablasyonu: en büyük etki \"önce varsayılan\" kuralından")
    save(fig, "2_prompt_ablation.png")


def fig_budget(d):
    d = d[d["tag"].isin([t for t, _, _ in METHODS]) & (d["search_space"] == "default")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        for tag, label, color in METHODS:
            x = d[d["tag"] == tag]
            per_rep = x.groupby(["budget", "rep"])[f"{split}_normalized"].mean()  # mean over 4 datasets
            g = per_rep.groupby("budget").agg(["mean", "std", "count"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, color=color,
                        label=label)
        ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.text(20.3, 1.0, "referansın\nen iyisi", fontsize=7, va="center")
        ax.set_xticks([5, 8, 10, 20])
        ax.set_xlabel("Bütçe (eğitim hakkı)")
        ax.set_title(f"{split.capitalize()}, normalize skor")
    axes[0].set_ylabel("Normalize skor (1 = referansın en iyisi)")
    axes[0].legend(loc="lower right")
    fig.suptitle("Bütçe × yöntem: iki ajan birbirine yakın, rastgele arama hep geride (hata çubuğu = seed sapması)")
    save(fig, "3_budget_method.png")


def fig_paired(d):
    x = d[(d["budget"] == 10) & d["tag"].isin(["qwen3-no-hints", "qwen3-no-feedback"])]
    p = x.pivot_table(index=["dataset", "rep"], columns="tag", values=["val_score", "test_score"]).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        diff = p[(f"{split}_score", "qwen3-no-hints")] - p[(f"{split}_score", "qwen3-no-feedback")]
        for i, ds in enumerate(DATASETS):
            v = diff.loc[ds].values
            ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, len(v)), v, color="#2563eb", alpha=0.5, s=18)
            ax.errorbar(i, v.mean(), yerr=v.std(), fmt="D", color="black", capsize=4, ms=5)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(DATASETS)), [DS_LABEL[s] for s in DATASETS])
        ax.set_title(f"{split.capitalize()} skoru farkı")
    axes[0].set_ylabel("Geri bildirimli − geri bildirimsiz")
    fig.suptitle("Bütçe 10, eşli fark (nokta = seed, elmas = ortalama ± sapma): sıfırın etrafında")
    save(fig, "4_budget10_paired_diff.png")


def curve(run: str, budget: int) -> list[float]:
    best, out = -np.inf, []
    for line in (RUNS / run / "steps.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line).get("result") or {}
        if r.get("budget_used"):
            best = max(best, r["val_score"])
            out.append(best)
    return (out + [out[-1]] * budget)[:budget] if out else []


def fig_curves(d):
    ref = load_reference()
    x = d[d["budget"] == 20]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, ds in zip(axes.flat, DATASETS):
        for tag, label, color in METHODS:
            runs = x[(x["tag"] == tag) & (x["dataset"] == ds)]["run"]
            cs = np.array([c for c in (curve(r, 20) for r in runs) if len(c) == 20])
            if not len(cs):
                continue
            steps = np.arange(1, 21)
            ax.plot(steps, cs.mean(0), color=color, label=label + (f" ({len(cs)} seed ort.)" if len(cs) > 1 else ""),
                    marker="o", ms=2.5)
            if len(cs) > 1:
                ax.fill_between(steps, cs.min(0), cs.max(0), color=color, alpha=0.15)
        m, v = ref.best(ds)
        ax.axhline(v, color="black", ls="--", lw=0.8)
        ax.text(20.4, v, f"referans\n({m})", fontsize=7, va="center")
        ax.axvline(7.5, color="#9ca3af", ls=":", lw=1)
        ax.set_title(DS_LABEL[ds])
        ax.set_xlim(0.5, 20.5)
        ax.set_xticks([1, 5, 7, 10, 15, 20])
        lo = np.nanmin([cs.min() for cs in [np.array([curve(r, 20) for r in x[x["dataset"] == ds]["run"]
                                                         if len(curve(r, 20)) == 20])]])
        ax.set_ylim(max(lo - 0.01, v - 0.15), None)
    for ax in axes[1]:
        ax.set_xlabel("Deneme sayısı (kesikli dikey çizgi: 7 varsayılan bitti)")
    for ax in axes[:, 0]:
        ax.set_ylabel("O ana kadarki en iyi val skoru")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("En iyi skor eğrisi, bütçe 20 (gölge: rastgele aramanın 5 seed aralığı)")
    save(fig, "5_best_score_curve.png")


def fig_behavior(d20):
    d20 = d20.copy()
    d20["trainings"] = d20["run"].map(_trainings)
    m = d20.groupby("tag")[["trainings", "invalid_replies"]].mean()
    labels = [s[0] for s in SETTINGS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in zip(axes, ("trainings", "invalid_replies"),
                              ("Koşu başına eğitim (bütçe 20)", "Koşu başına bozuk cevap")):
        bars(ax, labels, [("0.5B", [m.loc[s, col] if s in m.index else np.nan for _, s, _ in SETTINGS],
                           LLM_COLOR["0.5B"], 1, None),
                          ("qwen3:4b", [m.loc[b, col] if b in m.index else np.nan for _, _, b in SETTINGS],
                           LLM_COLOR["qwen3:4b"], 1, None)], width=0.35)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8, rotation=12)
    axes[0].axhline(20, color="black", ls="--", lw=0.8)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.suptitle("Davranış: 0.5B 1-3 eğitimden sonra bozuk cevaplara takılıyor, 4B bütçeyi kullanıyor")
    save(fig, "6_behaviour.png")


def fig_tuning(d):
    x = d[(d["budget"] == 10) & d["tag"].isin(["qwen3-no-hints", "qwen3-no-feedback"])].copy()
    extra = x["run"].map(_after_defaults)
    x["gain"] = extra.map(lambda e: max(0.0, (e["best_after"] or -1e9) - (e["best_before"] or 0)))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for j, (tag, label, color) in enumerate(METHODS[:2]):
        g = x[x["tag"] == tag].groupby("dataset")["gain"]
        means, stds = g.mean().reindex(DATASETS), g.std(ddof=0).reindex(DATASETS)
        b = ax.bar(np.arange(4) + (j - 0.5) * 0.35, means, 0.35, yerr=stds, capsize=3, color=color, label=label)
        ax.bar_label(b, fmt="%.4f", fontsize=7, padding=2)
    ax.set_xticks(range(4), [DS_LABEL[s] for s in DATASETS])
    ax.set_ylabel("Val kazancı (ayar − en iyi varsayılan)")
    ax.legend()
    ax.set_title("Bütçe 10: 7 varsayılandan sonraki 3 ayar denemesinin kazancı (3 seed)")
    save(fig, "7_tuning_gain.png")


def fig_hard(d):
    tags = [("hard-feedback", "Ajan, geri bildirimli", "#2563eb"), ("hard-no-feedback", "Ajan, geri bildirimsiz", "#f59e0b"),
            ("hard-random", "Rastgele arama", "#6b7280")]
    x = d[d["tag"].isin([t for t, _, _ in tags])]
    if x.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        for j, (tag, label, color) in enumerate(tags):
            for i, ds in enumerate(DATASETS):
                v = x[(x["tag"] == tag) & (x["dataset"] == ds)][f"{split}_normalized"].values
                if not len(v):
                    continue
                pos = i + (j - 1) * 0.26
                ax.bar(pos, v.mean(), 0.24, color=color, label=label if i == 0 else None)
                ax.scatter(np.full(len(v), pos), v, color="black", s=8, zorder=3)
        ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.set_xticks(range(4), [DS_LABEL[s] for s in DATASETS])
        ax.set_title(f"{split.capitalize()}, normalize skor")
    axes[0].set_ylabel("1 = referansın en iyi varsayılanı (noktalar = seed)")
    axes[0].legend(loc="lower left", fontsize=8)
    lo = np.nanmin(x[["val_normalized", "test_normalized"]].values)
    axes[0].set_ylim(max(0, lo - 0.05), None)
    fig.suptitle("Zor ortam pilotu: geniş ayar aralığı, \"önce varsayılan\" kapalı, bütçe 10")
    save(fig, "8_hard_setting.png")


def fig_small(d):
    tags = [("small-agent", "Ajan (bütçe 1 = zero-shot)", "#2563eb"), ("small-random", "Rastgele arama", "#6b7280")]
    x = d[d["tag"].isin([t for t, _, _ in tags])]
    if x.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        for tag, label, color in tags:
            per_rep = x[x["tag"] == tag].groupby(["budget", "rep"])[f"{split}_normalized"].mean()
            g = per_rep.groupby("budget").agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, color=color, label=label)
        ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.set_xticks(sorted(x["budget"].unique()))
        ax.set_xlabel("Bütçe (eğitim hakkı)")
        ax.set_title(f"{split.capitalize()}, normalize skor")
        o = d[d["tag"] == "one-shot"].groupby("rep")[f"{split}_normalized"].mean()
        if len(o):
            ax.errorbar([1], [o.mean()], yerr=[o.std() if len(o) > 1 else 0], marker="*", ms=12, capsize=3,
                        color="#16a34a", ls="none", label="Ajan, \"tek hakkın var\" prompt'u")
    axes[0].set_ylabel("1 = referansın en iyisi (hata çubuğu = seed sapması)")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Zero-shot (tek cevap) → ajan döngüsü (3, 5 hak) → rastgele arama")
    save(fig, "9_zero_shot_loop.png")


FULL = [("full-agent", "Agent, feedback (budget 1 = zero-shot)", "#2563eb"),
        ("full-no-feedback", "Agent, no feedback", "#f59e0b"), ("full-random", "Random search", "#6b7280")]


def fig_full(d):
    """Full experiment, all datasets: normalized score by budget and method (labels written in English)."""
    x = d[d["tag"].isin([t for t, _, _ in FULL] + ["full-one-shot"])]
    if x.empty:
        return
    n_ds = x["dataset"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        for tag, label, color in FULL:
            per_rep = x[x["tag"] == tag].groupby(["budget", "rep"])[f"{split}_normalized"].mean()
            if per_rep.empty:
                continue
            g = per_rep.groupby("budget").agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, color=color, label=label)
        o = x[x["tag"] == "full-one-shot"].groupby("rep")[f"{split}_normalized"].mean()
        if len(o):
            ax.errorbar([1], [o.mean()], yerr=[o.std() if len(o) > 1 else 0], marker="*", ms=13, capsize=3,
                        color="#16a34a", ls="none", label="Agent, one-shot prompt")
        ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.set_xscale("log")
        ticks = sorted(x["budget"].unique())
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Budget (training runs, log scale)")
        ax.set_title(f"{split.capitalize()}, normalized score")
    axes[0].set_ylabel("Normalized (1 = reference best; error bars = seed sd)")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Full experiment, {n_ds} datasets: zero-shot, agent loop and random search by budget")
    save(fig, "10_full_budget.png")


def fig_full_datasets(d):
    """Full experiment: test normalized score per dataset at budget 10, per method."""
    x = d[d["tag"].isin([t for t, _, _ in FULL]) & (d["budget"] == 10)]
    if x.empty:
        return
    datasets = sorted(x["dataset"].unique())
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.27
    for i, (tag, label, color) in enumerate(FULL):
        v = [x[(x["tag"] == tag) & (x["dataset"] == ds)]["test_normalized"].mean() for ds in datasets]
        ax.bar(np.arange(len(datasets)) + (i - 1) * w, v, w, color=color, label=label.split(" (")[0],
               edgecolor="white")
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_xticks(range(len(datasets)), [s.replace("_", " ") for s in datasets], rotation=20, ha="right")
    ax.set_ylabel("Test normalized (1 = reference best)")
    lo = np.nanmin(x["test_normalized"].groupby([x["tag"], x["dataset"]]).mean().values)
    ax.set_ylim(min(0, lo - 0.05), 1.25)
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    ax.set_title("Full experiment, budget 10: test normalized score per dataset (mean over seeds)")
    save(fig, "11_full_datasets_b10.png")


def main() -> None:
    global FIG, LANG
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "tr"], default="en", help="labels: English (default) or Turkish")
    ap.add_argument("--out", default=None, help="output folder (default results/figures, copied to report/figures)")
    args = ap.parse_args()
    LANG = args.lang
    if args.out:
        FIG = Path(args.out)
    FIG.mkdir(parents=True, exist_ok=True)
    d = load()
    d20 = d[(d["budget"] == 20) & d["llm_seed"].isna() & (d["search_space"] == "default")]
    fig_llm_size(d20)
    fig_ablation(d20)
    fig_budget(d)
    fig_paired(d)
    fig_curves(d)
    fig_behavior(d20)
    fig_tuning(d)
    fig_hard(d)
    fig_small(d)
    fig_full(d)
    fig_full_datasets(d)
    if not args.out:  # the report uses the same English figures
        import shutil
        rep = ROOT / "report" / "figures"
        rep.mkdir(parents=True, exist_ok=True)
        for png in FIG.glob("*.png"):
            shutil.copy2(png, rep / png.name)


if __name__ == "__main__":
    main()
