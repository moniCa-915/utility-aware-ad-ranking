"""Plot generation for report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_model_comparison(metrics: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    display = metrics.sort_values("attr_pr_auc", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(display["model"], display["attr_pr_auc"], color="#4477AA")
    ax.invert_yaxis()
    ax.set_xlabel("Attribution PR-AUC")
    ax.set_ylabel("Model")
    ax.set_title("Attribution prediction comparison")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_topk_lift(ranking: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for score, group in ranking.groupby("score"):
        group = group.sort_values("top_frac")
        ax.plot(group["top_frac"] * 100, group["lift"], marker="o", label=score)
    ax.set_xlabel("Top selected impressions (%)")
    ax.set_ylabel("Attribution lift over base rate")
    ax.set_title("Ranking lift by score definition")
    ax.grid(alpha=0.25)
    ax.legend(title="Score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_utility(ranking: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for score, group in ranking.groupby("score"):
        group = group.sort_values("top_frac")
        ax.plot(group["top_frac"] * 100, group["utility_avg"], marker="o", label=score)
    ax.set_xlabel("Top selected impressions (%)")
    ax.set_ylabel("Average logged utility proxy")
    ax.set_title("Offline utility by ranking score")
    ax.grid(alpha=0.25)
    ax.legend(title="Score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_architecture(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax.axis("off")
    boxes = [
        (0.04, 0.58, 0.15, "Current sparse\nfeatures"),
        (0.04, 0.18, 0.15, "Previous K\nimpressions"),
        (0.28, 0.58, 0.16, "Embeddings +\ndense features"),
        (0.28, 0.18, 0.16, "GRU history\nencoder"),
        (0.54, 0.38, 0.15, "Shared\ntrunk"),
        (0.78, 0.60, 0.14, "Click\nhead"),
        (0.78, 0.16, 0.14, "Attribution\nhead"),
        (0.82, 0.38, 0.16, "Utility-aware\nranking"),
    ]
    box_h = 0.20
    for x, y, w, text in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, box_h, fill=True, color="#E6EEF7", ec="#335577", lw=1.5))
        ax.text(x + w / 2, y + box_h / 2, text, ha="center", va="center", fontsize=9)
    arrows = [
        ((0.19, 0.68), (0.28, 0.68)),
        ((0.19, 0.28), (0.28, 0.28)),
        ((0.44, 0.68), (0.54, 0.50)),
        ((0.44, 0.28), (0.54, 0.46)),
        ((0.69, 0.52), (0.78, 0.69)),
        ((0.69, 0.44), (0.78, 0.25)),
        ((0.92, 0.68), (0.92, 0.58)),
        ((0.92, 0.38), (0.92, 0.36)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#333333"})
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.08, 0.88)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
