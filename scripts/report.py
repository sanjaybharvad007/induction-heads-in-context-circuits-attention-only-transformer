"""Draw the figures and tables from results/results.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, REF, LIGHTBLUE = "#191919", "#666666", "#e6e6e6", "#9a9a9a", "#8dbcf0"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})
M, CHANCE = R["models"], R["chance"]
TWO = [k for k in M if k.startswith("two layers, seed")]
ONE = [k for k in M if k.startswith("one layer")]
MAIN = M["two layers, seed 0"]


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chance_line(ax, label=True):
    ax.axhline(CHANCE, color=INK, lw=1, ls=":")
    if label:
        ax.text(0.99, CHANCE + 0.08, "guessing", fontsize=8.5, ha="right", transform=ax.get_yaxis_transform())


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for i, k in enumerate(ONE):
        log = np.array(M[k]["log"])
        axes[0].plot(log[:, 0], log[:, 1], color=ORANGE, lw=1.6, alpha=0.8, label="one layer" if i == 0 else None)
    for i, k in enumerate(TWO):
        log = np.array(M[k]["log"])
        axes[0].plot(log[:, 0], log[:, 1], color=BLUE, lw=1.6, alpha=0.8, label="two layers" if i == 0 else None)
    chance_line(axes[0])
    axes[0].set_ylim(0, 4)
    axes[0].set_xlabel("training steps")
    axes[0].set_ylabel("loss on the repeated half")
    axes[0].set_title("One layer cannot learn to copy; two can")
    axes[0].legend(loc="center", bbox_to_anchor=(0.62, 0.36))
    log = np.array(MAIN["log"])
    axes[1].plot(log[:, 0], log[:, 2], color=BLUE, lw=2, label="strongest second-layer head: attention to the answer")
    axes[1].plot(log[:, 0], log[:, 3], color=AQUA, lw=2, label="strongest first-layer head: attention to the previous token")
    axes[1].plot(log[:, 0], 1 - log[:, 1] / CHANCE, color=INK, lw=1.5, ls=":", label="share of the task solved (1 − loss ÷ guessing)")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlim(0, 2000)
    axes[1].set_xlabel("training steps")
    axes[1].set_title("The heads form as the loss falls")
    axes[1].legend(loc="lower right", fontsize=8.5)
    save(fig, "fig1_training.png")


def fig_heads():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    labels = ["itself", "1 back", "2 back", "3 back", "4 back", "start marker", "elsewhere"]
    colors = [REF, BLUE, LIGHTBLUE, AQUA, YELLOW, ORANGE, GRID]
    prof = np.array(MAIN["profile"])
    left = np.zeros(len(prof))
    for j, (lab, c) in enumerate(zip(labels, colors)):
        axes[0].barh(range(len(prof)), prof[:, j], left=left, color=c, edgecolor="white", linewidth=1, label=lab)
        left += prof[:, j]
    axes[0].set_yticks(range(len(prof)), [f"head {h}" for h in range(len(prof))])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("share of attention")
    axes[0].set_title("First layer: where each head looks")
    axes[0].grid(axis="y", visible=False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8.5)
    x = np.arange(len(MAIN["scores"]["induction"][1]))
    for i, (name, c, lab) in enumerate((("induction", BLUE, "the token after the earlier copy of this one (the answer)"), ("duplicate", YELLOW, "the earlier copy itself"), ("previous", REF, "the previous token"))):
        vals = MAIN["scores"][name][1]
        axes[1].bar(x + (i - 1) * 0.27, vals, 0.25, color=c, label=lab)
        for xi, v in zip(x + (i - 1) * 0.27, vals):
            axes[1].text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x, [f"head {h}" for h in x])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("share of attention")
    axes[1].set_title("Second layer: every head attends to the answer")
    axes[1].grid(axis="x", visible=False)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
    save(fig, "fig2_heads.png")
