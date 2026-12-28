"""Recreate the summaries and figures from all 48 runs."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix, f1_score

METHODS = ["CE", "L2", "Dropout", "Smooth"]
COLORS = ["#334155", "#007f86", "#b45309", "#7555a3"]
KEYS = ["seed", "noise_rate", "method"]


def main(folder):
    runs = pd.read_csv(folder / "runs.csv")
    pred = pd.read_csv(folder / "predictions.csv")
    assert len(runs) == 48 and not runs.duplicated(KEYS).any()
    assert len(pred) == 48 * 360 and not pred.duplicated(KEYS + ["sample_id"]).any()
    for key, group in pred.groupby(KEYS):
        r = runs.set_index(KEYS).loc[key]
        assert np.isclose(r.accuracy, (group.actual == group.predicted).mean())
        assert np.isclose(
            r.macro_f1, f1_score(group.actual, group.predicted, average="macro")
        )
    summary = (
        runs.groupby(["noise_rate", "method"])
        .agg(
            acc_mean=("accuracy", "mean"),
            acc_sd=("accuracy", "std"),
            f1_mean=("macro_f1", "mean"),
            f1_sd=("macro_f1", "std"),
        )
        .reset_index()
    )
    summary.to_csv(folder / "summary.csv", index=False)
    baseline = runs[runs.method == "CE"][["seed", "noise_rate", "accuracy"]].rename(
        columns={"accuracy": "base"}
    )
    paired = runs.merge(baseline, on=["seed", "noise_rate"])
    paired["delta_pp"] = (paired.accuracy - paired.base) * 100
    diffs = (
        paired.groupby(["noise_rate", "method"])
        .delta_pp.agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    diffs.to_csv(folder / "paired.csv", index=False)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3), layout="constrained")
    for ax, mean, sd, axis_label in zip(
        axes,
        ["acc_mean", "f1_mean"],
        ["acc_sd", "f1_sd"],
        ["Accuracy (%)", "Macro-F1 (%)"],
    ):
        for method, color in zip(METHODS, COLORS):
            s = summary[summary.method == method]
            ax.errorbar(
                s.noise_rate * 100,
                s[mean] * 100,
                yerr=s[sd] * 100,
                marker="o",
                capsize=3,
                color=color,
                label=method,
            )
        ax.set(
            xlabel="Training label noise (%)", ylabel=axis_label, xticks=[0, 10, 20, 30]
        )
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(folder / "performance.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for i, (method, color) in enumerate(zip(METHODS[1:], COLORS[1:])):
        for rate, group in paired[paired.method == method].groupby("noise_rate"):
            x = rate * 100 + (i - 1) * 1.6
            ax.scatter(
                np.full(len(group), x), group.delta_pp, color=color, alpha=0.43, s=25
            )
            ax.errorbar(
                x,
                group.delta_pp.mean(),
                yerr=group.delta_pp.std(),
                fmt="D",
                color=color,
                capsize=3,
                label=method if rate == 0 else None,
            )
    ax.axhline(0, color="black", lw=0.7)
    ax.set(
        xlabel="Training label noise (%)",
        ylabel="Accuracy difference vs CE (pp)",
        xticks=[0, 10, 20, 30],
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(folder / "paired.png", dpi=180)
    plt.close(fig)
    subset = pred[(pred.noise_rate == 0.3) & (pred.method == "CE")]
    cm = confusion_matrix(subset.actual, subset.predicted, labels=np.arange(10))
    np.savetxt(folder / "confusion_ce30.csv", cm, fmt="%d", delimiter=",")
    fig, ax = plt.subplots(figsize=(5.05, 4.4), layout="constrained")
    im = ax.imshow(cm, cmap="Blues")
    for a in range(10):
        for b in range(10):
            ax.text(
                b,
                a,
                str(cm[a, b]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[a, b] > cm.max() / 2 else "#222222",
            )
    ax.set(
        xlabel="Predicted class",
        ylabel="True class",
        xticks=range(10),
        yticks=range(10),
    )
    fig.colorbar(im, ax=ax, shrink=0.8, label="Predictions (3 seeds)")
    fig.savefig(folder / "confusion.png", dpi=180)
    plt.close(fig)
    errors = (
        subset[subset.actual != subset.predicted]
        .groupby(["sample_id", "actual", "predicted"])
        .agg(n=("seed", "count"), confidence=("confidence", "mean"))
        .reset_index()
        .sort_values(["n", "confidence"], ascending=False)
        .head(6)
    )
    errors.to_csv(folder / "failure_cases.csv", index=False)
    data = load_digits()
    fig, axes = plt.subplots(1, 6, figsize=(9.6, 2.15), layout="constrained")
    for ax, (_, r) in zip(axes, errors.iterrows()):
        ax.imshow(data.images[int(r.sample_id)], cmap="gray_r", vmin=0, vmax=16)
        ax.set_title(
            f"ID {int(r.sample_id)}\n{int(r.actual)} → {int(r.predicted)}\n{int(r.n)}/3 seeds",
            fontsize=9,
        )
        ax.axis("off")
    fig.savefig(folder / "errors.png", dpi=180)
    plt.close(fig)
    print(summary.round(5).to_string(index=False))
    print(diffs.round(3).to_string(index=False))
    print(errors.to_string(index=False))
    print(
        "off-diagonal top:",
        sorted(
            [(int(cm[i, j]), i, j) for i in range(10) for j in range(10) if i != j],
            reverse=True,
        )[:6],
    )
    print("recall", (cm.diagonal() / cm.sum(1)).round(3))
    print("duplicate pixel rows", len(data.data) - len(np.unique(data.data, axis=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    main(parser.parse_args().results)
