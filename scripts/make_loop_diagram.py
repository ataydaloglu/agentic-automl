"""Draw the agent's feedback loop for the report: report/figures/0_feedback_loop.png."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "report" / "figures" / "0_feedback_loop.png"

L, R, W, H = 0.5, 4.6, 3.5, 1.0  # left / right column x, box width and height
BOXES = [  # (x, y, width, text, color)
    (L, 5.2, W, "System prompt + first message\n(task, metric, data profile,\nmodel catalog)", "#e5e7eb"),
    (L, 3.6, W, "LLM (qwen3:4b-instruct)\nreads the state note and answers\nwith ONE tool call + a reason",
     "#dbeafe"),
    (R, 3.6, W, "train_model(model, params)\n5-fold CV on the training split\n(defaults-first, validation, cache)",
     "#fef3c7"),
    (R, 2.0, W, "FEEDBACK: val score, train score,\ngap, runs left, best so far", "#fef3c7"),
    (L, 2.0, W, "State note updated: results table,\nbest run, runs left,\nmodels not tried yet", "#dcfce7"),
    (L, 0.3, R + W - L, "finish(run_id)   (automatic if the budget runs out)\nthe chosen run is refit on the "
                        "whole training split and scored ONCE on the test split", "#fce7f3"),
]


def box(ax, x, y, w, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, H, boxstyle="round,pad=0.05,rounding_size=0.12", fc=color, ec="#374151",
                                lw=1))
    ax.text(x + w / 2, y + H / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, a, b, label=None, rad=0.0, label_xy=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#374151",
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        x, y = label_xy or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ax.text(x, y, label, ha="center", va="center", fontsize=8, style="italic",
                bbox=dict(fc="white", ec="none", pad=1))


def main() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for x, y, w, t, c in BOXES:
        box(ax, x, y, w, t, c)
    mid = L + W / 2
    arrow(ax, (mid, 5.15), (mid, 4.65))
    arrow(ax, (L + W + 0.05, 4.1), (R - 0.05, 4.1))
    arrow(ax, (R + W / 2, 3.55), (R + W / 2, 3.05))
    arrow(ax, (R - 0.05, 2.5), (L + W + 0.05, 2.5))
    arrow(ax, (mid, 3.05), (mid, 3.55), "next turn", label_xy=(mid + 0.6, 3.3))
    arrow(ax, (L - 0.05, 4.1), (L - 0.05, 0.85), rad=0.3)
    ax.text(L - 1.05, 2.5, "finish, or\nno runs left", ha="center", va="center", fontsize=8, style="italic")
    ax.text((L + R + W) / 2, 1.6, "repeat until finish or the budget is used", ha="center", fontsize=8.5,
            color="#6b7280")
    ax.set_xlim(-1.2, R + W + 0.2)
    ax.set_ylim(0.2, 6.4)
    ax.axis("off")
    ax.set_title("How an episode runs: the agent's feedback loop", fontsize=11)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
