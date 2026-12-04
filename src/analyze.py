"""Builds the results table and the report figures from outputs/final/*.json."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

import config as C
import data
import models

# first three slots of a CVD-validated categorical palette; colour = initialisation everywhere
COLOR = {"scratch": "#257de0", "simclr": "#f47230", "imagenet": "#00b894"}
NAME = {"scratch": "Scratch", "simclr": "SimCLR", "imagenet": "ImageNet"}
KIND = {"finetune": "fine-tune", "probe": "linear probe"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
FIG = C.OUT_DIR / "figures"


def load():
    rows = []
    for p in sorted((C.OUT_DIR / "final").glob("*.json")):
        r = json.loads(p.read_text())
        kind = "probe" if "_probe_" in p.stem else "finetune"
        rows.append({"init": r["cfg"]["init"], "kind": kind, "fraction": r["cfg"]["fraction"],
                     "seed": r["cfg"]["seed"], "acc": r["test"]["acc"], "f1": r["test"]["macro_f1"],
                     "lr_or_C": r["cfg"].get("lr", r["cfg"].get("C"))})
    if not rows:
        raise SystemExit("no results in outputs/final")
    return pd.DataFrame(rows)


def table(df):
    g = df.groupby(["init", "kind", "fraction"]).agg(
        n=("seed", "count"), acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std")).reset_index()
    g.to_csv(C.OUT_DIR / "results.csv", index=False)
    df.to_csv(C.OUT_DIR / "results_per_run.csv", index=False)
    lines = ["| Method | Labels | Runs | Accuracy (%) | Macro-F1 (%) |", "|---|---|---|---|---|"]
    for _, r in g.sort_values(["fraction", "acc_mean"]).iterrows():
        pm = lambda m, s: f"{100 * m:.2f} ± {100 * s:.2f}" if not np.isnan(s) else f"{100 * m:.2f}"
        kind = "" if r.init == "scratch" else f" + {KIND[r.kind]}"
        lines.append(f"| {NAME[r.init]}{kind} | {int(100 * r.fraction)}% | {r.n} | "
                     f"{pm(r.acc_mean, r.acc_std)} | {pm(r.f1_mean, r.f1_std)} |")
    (C.OUT_DIR / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return g


def fig_fraction(g):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ends = []
    for (init, kind), r in g.groupby(["init", "kind"]):
        r = r.sort_values("fraction")
        name = "Scratch" if init == "scratch" else f"{NAME[init]} {KIND[kind]}"
        ax.errorbar(100 * r.fraction, 100 * r.acc_mean, yerr=100 * r.acc_std.fillna(0), color=COLOR[init],
                    lw=2, marker="o", ms=6, capsize=3, ls="-" if kind == "finetune" else "--", label=name)
        ends.append([100 * r.acc_mean.iloc[-1], name])
    lo, hi = ax.get_ylim()
    gap, prev = 0.06 * (hi - lo), -np.inf       # push direct labels apart so they never overlap
    for y, name in sorted(ends):
        y = max(y, prev + gap)
        ax.annotate(name, (112, y), va="center", fontsize=8, annotation_clip=False)
        prev = y
    ax.set(xscale="log", xlabel="Labeled training data (%)", ylabel="Test accuracy (%)", xlim=(8, 108))
    ax.set_xticks([100 * f for f in C.FRACTIONS], [f"{int(100 * f)}" for f in C.FRACTIONS])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(FIG / "label_fraction.png")
    plt.close(fig)


def fig_confusion():
    inits = [i for i in C.FINETUNE_INITS if (C.OUT_DIR / "final" / f"{i}_100pct_finetune_s0.json").exists()]
    fig, axes = plt.subplots(1, len(inits), figsize=(3.4 * len(inits), 3.4), squeeze=False)
    for ax, init in zip(axes[0], inits):
        r = json.loads((C.OUT_DIR / "final" / f"{init}_100pct_finetune_s0.json").read_text())
        m = np.array(r["test"]["confusion"], float)
        m = 100 * m / m.sum(1, keepdims=True).clip(min=1)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
        for i in range(10):
            for j in range(10):
                if m[i, j] >= 1:
                    ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if m[i, j] > 55 else INK)
        ax.set_xticks(range(10), C.CLASSES, rotation=90, fontsize=7)
        ax.set_yticks(range(10), C.CLASSES if init == inits[0] else [""] * 10, fontsize=7)
        ax.set_title(f"{NAME[init]}", fontsize=9)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0][0].set_ylabel("True class (row %, seed 0)")
    fig.savefig(FIG / "confusion.png")
    plt.close(fig)


def fig_simclr():
    h = json.loads((C.OUT_DIR / "simclr" / "history.json").read_text())["history"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.4))
    a.plot([r["epoch"] for r in h], [r["loss"] for r in h], color=COLOR["simclr"], lw=2)
    a.set(xlabel="Epoch", ylabel="NT-Xent loss")
    k = [r for r in h if "knn_val_acc" in r]
    b.plot([r["epoch"] for r in k], [100 * r["knn_val_acc"] for r in k], color=COLOR["simclr"], lw=2)
    b.set(xlabel="Epoch", ylabel="kNN val accuracy (%)")
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "simclr_curves.png")
    plt.close(fig)


def _spread_labels(pos, names, iters=300):
    """Pushes label centres (axes fraction) apart vertically until their text boxes no longer overlap."""
    pos = pos.copy()
    half_w = np.array([0.011 * len(n) + 0.01 for n in names])
    h = 0.06
    for _ in range(iters):
        moved = False
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                dx, dy = pos[j] - pos[i]
                if abs(dx) < half_w[i] + half_w[j] and abs(dy) < h:
                    step = (h - abs(dy)) / 2 + 1e-3
                    sign = 1.0 if dy >= 0 else -1.0
                    pos[i, 1] -= sign * step
                    pos[j, 1] += sign * step
                    moved = True
        pos[:, 1] = pos[:, 1].clip(0.03, 0.97)
        if not moved:
            break
    return pos


def fig_tsne(device):
    """Frozen features of validation images; hue = animal/vehicle, class names at centroids
    (ten categorical hues could not be told apart reliably)."""
    _, (x, y) = data.load_train_val()
    vehicle = torch.tensor([c in ("airplane", "car", "ship", "truck") for c in C.CLASSES])[y].numpy()
    panels = [("scratch", "Random init"), ("simclr", "SimCLR"), ("imagenet", "ImageNet")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (init, title) in zip(axes, panels):
        torch.manual_seed(0)
        f = models.extract(models.backbone(init).to(device), x, device)
        f = torch.nn.functional.normalize(f, dim=1).numpy()
        e = TSNE(perplexity=30, init="pca", random_state=0).fit_transform(f)
        for mask, col, lab in ((vehicle, COLOR["scratch"], "vehicle"), (~vehicle, COLOR["simclr"], "animal")):
            ax.scatter(*e[mask].T, s=10, color=col, alpha=0.6, lw=0, label=lab)
        lo, hi = e.min(0), e.max(0)
        med = np.array([np.median(e[y.numpy() == c], axis=0) for c in range(C.NUM_CLASSES)])
        frac = (med - lo) / (hi - lo)
        for c, (n, xy) in enumerate(zip(C.CLASSES, _spread_labels(frac, C.CLASSES))):
            moved = np.abs(xy - frac[c]).max() > 0.01
            ax.annotate(n, med[c], xytext=lo + xy * (hi - lo), textcoords="data", ha="center", va="center",
                        fontsize=7, weight="bold", bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 0.8},
                        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6} if moved else None)
        ax.set_title(title, fontsize=9)
        ax.set(xticks=[], yticks=[])
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "tsne.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tsne", action="store_true", help="skip the only figure that needs the GPU")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_fraction(table(load()))
    fig_confusion()
    fig_simclr()
    if not args.no_tsne:
        fig_tsne(torch.device("cuda"))
    print("figures ->", FIG)
