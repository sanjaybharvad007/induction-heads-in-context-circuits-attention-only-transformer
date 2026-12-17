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


def fig_causal():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    names = ["intact", "hidden from\nqueries", "hidden from\nkeys", "hidden from\nvalues"]
    vals = [[M[k]["path_cut"]["baseline"]] + [M[k]["path_cut"][s]["all"] for s in "QKV"] for k in TWO]
    mean = np.mean(vals, axis=0)
    axes[0].bar(range(4), mean, 0.65, color=[REF, AQUA, ORANGE, YELLOW])
    for i in range(4):
        axes[0].scatter(np.full(len(vals), i) + np.linspace(-0.15, 0.15, len(vals)), [v[i] for v in vals], s=18, color=INK, zorder=3)
        axes[0].text(i, max(v[i] for v in vals) + 0.12, f"{mean[i]:.2f}", ha="center", fontsize=8.5)
    axes[0].axhline(CHANCE, color=INK, lw=1, ls=":")
    axes[0].text(0.02, CHANCE + 0.08, "guessing", fontsize=8.5, transform=axes[0].get_yaxis_transform())
    axes[0].set_ylim(0, 4.2)
    axes[0].set_xticks(range(4), names, fontsize=8.5)
    axes[0].set_ylabel("loss on the repeated half")
    axes[0].set_title("Cutting one path between the layers (5 models)")
    axes[0].grid(axis="x", visible=False)
    restored = MAIN["patching"]["restored"]
    labels = [f"L1 h{h}" for h in range(len(restored[0]))] + [f"L2 h{h}" for h in range(len(restored[1]))]
    vals = restored[0] + restored[1]
    axes[1].bar(range(len(vals)), [100 * v for v in vals], 0.7, color=[AQUA] * len(restored[0]) + [BLUE] * len(restored[1]))
    for i, v in enumerate(vals):
        axes[1].text(i, 100 * v, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(range(len(vals)), labels, fontsize=8)
    axes[1].set_ylabel("performance restored, percent")
    axes[1].set_title("Patching one head's clean output into a broken run")
    axes[1].grid(axis="x", visible=False)
    kinds = {"K": "keys", "Q": "queries", "V": "values"}
    data = [np.array(MAIN["composition"][k]).ravel() for k in kinds]
    for i, d in enumerate(data):
        axes[2].scatter(np.full(len(d), i) + np.linspace(-0.2, 0.2, len(d)), d, s=26, color=BLUE, alpha=0.8, edgecolor="white", linewidth=0.5)
    axes[2].axhline(1 / np.sqrt(R["width"]), color=INK, lw=1, ls=":")
    axes[2].text(0.99, 1 / np.sqrt(R["width"]) + 0.006, "unrelated matrices", fontsize=8.5, ha="right", transform=axes[2].get_yaxis_transform())
    axes[2].set_xticks(range(3), [f"read by\n{v}" for v in kinds.values()], fontsize=8.5)
    axes[2].set_ylim(0, 0.4)
    axes[2].set_ylabel("composition score from the weights")
    axes[2].set_title("The weight-based score sees nothing")
    axes[2].grid(axis="x", visible=False)
    save(fig, "fig3_causal.png")


def fig_length():
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for key, color, label in (("two layers, seed 0", BLUE, f"trained on lengths {R['lengths'][0]} to {R['lengths'][1]}"), ("wide lengths", AQUA, "trained on lengths 2 to 32")):
        d = M[key]["by_length"]
        ax.plot(list(d), list(d.values()), color=color, lw=2, marker="o", ms=5, mec="white", label=label)
    chance_line(ax)
    lengths = list(MAIN["by_length"])
    ax.axvspan(lengths.index(str(R["lengths"][0])), lengths.index(str(R["lengths"][1])), color=BLUE, alpha=0.08, lw=0)
    ax.set_ylim(0, 4.6)
    ax.set_xlabel("length of the repeated block at test time (shaded: seen in training by the first model)")
    ax.set_ylabel("loss on the repeated half")
    ax.set_title("The learned algorithm does not transfer to unseen lengths")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, "fig4_length.png")


def tables():
    f2 = lambda v: f"{v:.2f}"
    row_of = lambda vals: " ".join(f2(v) for v in vals)
    out = ["# Result tables", "", f"Generated by `scripts/report.py`. Vocabulary {R['vocab']}, width {R['width']}, {R['steps']:,} training steps, block lengths {R['lengths'][0]} to {R['lengths'][1]} "
           f"unless stated; measured on blocks of length {R['probe_length']}. Guessing gives a loss of {CHANCE:.2f}.", "", "## All models", "",
           "| Model | Parameters | Loss, repeated half | Loss, first half | Loss when nothing repeats | Step at which the loss fell below half of guessing | Strongest induction score | Strongest previous-token score |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, m in M.items():
        ind = max(max(r) for r in m["scores"]["induction"]); prev = max(max(r) for r in m["scores"]["previous"])
        out.append(f"| {k} | {m['parameters']:,} | {m['second']:.2f} | {m['first']:.2f} | {m['control']:.2f} | {m['learned_at'] if m['learned_at'] else 'never'} | {ind:.2f} | {prev:.2f} |")
    out += ["", "## The main model (two layers, seed 0), head by head", "", "| Head | Attention to the answer | To the earlier copy | To the previous token | Loss with this head averaged out | Performance restored by patching it | Copying score |", "|---|---:|---:|---:|---:|---:|---:|"]
    for layer in range(2):
        for h in range(len(MAIN["scores"]["induction"][layer])):
            copy = f"{MAIN['copying'][h]:.2f}" if layer == 1 else "–"
            out.append(f"| layer {layer + 1}, head {h} | " + " | ".join(f2(MAIN["scores"][n][layer][h]) for n in ("induction", "duplicate", "previous")) + f" | {MAIN['ablation']['heads'][layer][h]:.2f} | {100 * MAIN['patching']['restored'][layer][h]:.0f}% | {copy} |")
    out += ["", f"Intact loss {MAIN['ablation']['baseline']:.2f}; with the first copy corrupted {MAIN['patching']['corrupted']:.2f}.", "", "### Where first-layer heads look (share of attention)", "",
            "| Head | Itself | 1 back | 2 back | 3 back | 4 back | Start marker | Elsewhere |", "|---|" + "---:|" * 7]
    out += [f"| {h} | " + " | ".join(f2(v) for v in row) + " |" for h, row in enumerate(MAIN["profile"])]
    out += ["", "## Cutting one path between the layers (loss on the repeated half)", "", "| Model | Intact | First layer hidden from queries | From keys | From values | From keys, one head at a time |", "|---|---:|---:|---:|---:|---|"]
    for k, m in M.items():
        if "path_cut" in m:
            c = m["path_cut"]
            out.append(f"| {k} | {c['baseline']:.2f} | {c['Q']['all']:.2f} | {c['K']['all']:.2f} | {c['V']['all']:.2f} | {row_of(c['K']['each'])} |")
    out += ["", "## Composition scores computed from the weights (main model)", "", f"Rows: first-layer heads; columns: second-layer heads. Unrelated matrices score about {1 / np.sqrt(R['width']):.3f}.", ""]
    for kind, name in (("K", "keys"), ("Q", "queries"), ("V", "values")):
        out += [f"Read by {name}:", "", "| | " + " | ".join(f"L2 h{h}" for h in range(len(MAIN['composition'][kind][0]))) + " |", "|---|" + "---:|" * len(MAIN["composition"][kind][0])]
        out += [f"| L1 h{h} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for h, row in enumerate(MAIN["composition"][kind])] + [""]
    lengths = list(MAIN["by_length"])
    out += ["## Block lengths at test time (loss on the repeated half)", "", "| Model | " + " | ".join(lengths) + " | Third copy of a length-12 block |", "|---|" + "---:|" * (len(lengths) + 1)]
    for key in ("two layers, seed 0", "wide lengths"):
        out.append(f"| {key} | " + " | ".join(f2(v) for v in M[key]["by_length"].values()) + f" | {M[key]['three_repeats']:.2f} |")
    (ROOT / "results" / "tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    fig_training(); fig_heads(); fig_causal(); fig_length(); tables()
    print("wrote 4 figures and tables.md")
