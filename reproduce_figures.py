"""Rebuild the main figures from saved measurements, without loading datasets."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DOMAINS = {
    "digits": ["mnist", "mnist_m", "usps", "svhn"],
    "pacs": ["photo", "art_painting", "cartoon", "sketch"],
}
METHODS = ["scratch", "full_ft", "partial_ft", "full_ft_aug"]
LABELS = {
    "scratch": "From scratch",
    "full_ft": "Full fine-tuning",
    "partial_ft": "Partial fine-tuning",
    "full_ft_aug": "Fine-tuning + augmentation",
    "source_only": "Single source",
    "source_aug": "Source augmentation",
    "multi_full": "Multiple sources",
}


def summarize(measurements):
    rows = measurements.copy()
    rows = rows[~((rows.method == "source_only") & (rows.source == rows.target))]
    per_seed = rows.groupby(["k", "method", "seed"], as_index=False).acc.mean()
    table = per_seed.groupby(["k", "method"]).acc.agg(["mean", "std", "count"]).reset_index()
    table["accuracy_pct"] = 100 * table["mean"]
    table["sd_pp"] = 100 * table["std"]
    return table


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def matrix_plot(data, group, out):
    source = data[data.method == "source_only"]
    domains = DOMAINS[group]
    matrix = 100 * source.pivot_table(index="source", columns="target", values="acc")
    matrix = matrix.reindex(index=domains, columns=domains)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    image = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Accuracy (%)")
    ax.set_xticks(range(4), domains, rotation=25, ha="right")
    ax.set_yticks(range(4), domains)
    ax.set_xlabel("Target domain")
    ax.set_ylabel("Source domain")
    ax.set_title(group.upper() + ": source-to-target accuracy")
    for i in range(4):
        for j in range(4):
            value = matrix.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 55 else "black",
            )
    save(fig, out / f"{group}_matrix.png")
    matrix.to_csv(out / f"{group}_matrix.csv")


def curve_plot(table, group, out):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in METHODS:
        part = table[(table.method == method) & (table.k > 0)].sort_values("k")
        ax.errorbar(
            part.k,
            part.accuracy_pct,
            yerr=part.sd_pp.fillna(0),
            marker="o",
            capsize=3,
            label=LABELS[method],
        )
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([1, 5, 10, 50], ["1", "5", "10", "50"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Labeled target images per class")
    ax.set_ylabel("Target accuracy (%)")
    ax.set_title(group.upper() + ": mean over transfer directions")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    save(fig, out / f"{group}_curves.png")


def zero_plot(table, group, out):
    order = ["source_only", "source_aug", "multi_full"]
    part = table[table.k == 0].set_index("method").loc[order]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        np.arange(3),
        part.accuracy_pct,
        yerr=part.sd_pp.fillna(0),
        capsize=4,
        color=["#78909c", "#43a047", "#1e88e5"],
    )
    ax.set_xticks(np.arange(3), [LABELS[m] for m in order])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Target accuracy (%)")
    ax.set_title(group.upper() + ": no labeled target images")
    for i, value in enumerate(part.accuracy_pct):
        ax.text(i, value + 3, f"{value:.2f}%", ha="center")
    save(fig, out / f"{group}_zero.png")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "outputs/reference_figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for group in DOMAINS:
        folder = root / "reference_results" / group
        measurements = pd.read_csv(folder / "metrics.csv")
        table = summarize(measurements)
        # Recomputed means must agree with the reported CSV; no training is performed.
        expected = pd.read_csv(folder / "scores_by_budget.csv")
        checked = table.merge(expected, on=["k", "method"], suffixes=("_new", "_saved"))
        if len(checked) != 19 or not np.allclose(
            checked.accuracy_pct_new, checked.accuracy_pct_saved
        ):
            raise ValueError(f"{group}: saved measurements and summary disagree")
        table.to_csv(args.output / f"{group}_summary.csv", index=False)
        matrix_plot(measurements, group, args.output)
        curve_plot(table, group, args.output)
        zero_plot(table, group, args.output)
    print(f"Saved six figures and their tables to {args.output.resolve()}")


if __name__ == "__main__":
    main()
