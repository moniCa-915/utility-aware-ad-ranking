#!/usr/bin/env python3
"""Build richer diagnostics from a completed full-data run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from criteo_project.data import chronological_split, fit_value_tables, load_raw  # noqa: E402


def pct(x: float) -> float:
    return 100.0 * x


def safe_auc(metric_fn, y_true: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(metric_fn(y_true, score))


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def temporal_drift(df: pd.DataFrame, out_csv: Path, out_png: Path, bins: int = 10) -> pd.DataFrame:
    rows = []
    n = len(df)
    for i in range(bins):
        start = int(i * n / bins)
        end = int((i + 1) * n / bins)
        chunk = df.iloc[start:end]
        rows.append(
            {
                "bin": i + 1,
                "rows": len(chunk),
                "timestamp_min": int(chunk["timestamp"].min()),
                "timestamp_max": int(chunk["timestamp"].max()),
                "click_rate": float(chunk["click"].mean()),
                "conversion_rate": float(chunk["conversion"].mean()),
                "attribution_rate": float(chunk["attribution"].mean()),
                "mean_cost": float(chunk["cost"].mean()),
                "campaigns": int(chunk["campaign"].nunique()),
                "users": int(chunk["uid"].nunique()),
            }
        )
    drift = pd.DataFrame(rows)
    drift.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(drift["bin"], pct(drift["click_rate"]), marker="o", label="Click")
    ax.plot(drift["bin"], pct(drift["conversion_rate"]), marker="o", label="Conversion")
    ax.plot(drift["bin"], pct(drift["attribution_rate"]), marker="o", label="Attribution")
    ax.set_xlabel("Chronological decile")
    ax.set_ylabel("Label rate (%)")
    ax.set_title("Temporal drift in label rates")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return drift


def history_summary(df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    counts = df["uid"].value_counts()
    duplicated = df["uid"].duplicated()
    rows = [
        {"metric": "users", "value": int(len(counts))},
        {"metric": "single_impression_users", "value": int((counts == 1).sum())},
        {"metric": "repeat_users", "value": int((counts > 1).sum())},
        {"metric": "repeat_user_rate", "value": float((counts > 1).mean())},
        {"metric": "rows_with_prior_user_event", "value": int(duplicated.sum())},
        {"metric": "rows_with_prior_user_event_rate", "value": float(duplicated.mean())},
        {"metric": "mean_impressions_per_user", "value": float(counts.mean())},
        {"metric": "p90_impressions_per_user", "value": float(counts.quantile(0.90))},
        {"metric": "p99_impressions_per_user", "value": float(counts.quantile(0.99))},
        {"metric": "max_impressions_per_user", "value": int(counts.max())},
    ]
    summary = pd.DataFrame(rows)
    summary.to_csv(out_csv, index=False)
    return summary


def delay_summary(df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    conv = df[(df["conversion"] == 1) & (df["conversion_timestamp"] >= 0)].copy()
    attr = df[(df["attribution"] == 1) & (df["conversion_timestamp"] >= 0)].copy()
    rows = []
    for name, chunk in [("conversion", conv), ("attribution", attr)]:
        delay = (chunk["conversion_timestamp"] - chunk["timestamp"]).clip(lower=0)
        rows.append(
            {
                "label": name,
                "rows": int(len(chunk)),
                "delay_mean_days": float(delay.mean() / 86400.0),
                "delay_p50_days": float(delay.quantile(0.50) / 86400.0),
                "delay_p90_days": float(delay.quantile(0.90) / 86400.0),
                "delay_p99_days": float(delay.quantile(0.99) / 86400.0),
                "delay_max_days": float(delay.max() / 86400.0),
                "within_1_day_rate": float((delay <= 86400).mean()),
                "within_7_day_rate": float((delay <= 7 * 86400).mean()),
            }
        )
    rows.append(
        {
            "label": "label_horizon",
            "rows": int(len(df)),
            "delay_mean_days": float("nan"),
            "delay_p50_days": float("nan"),
            "delay_p90_days": float("nan"),
            "delay_p99_days": float("nan"),
            "delay_max_days": float((df["conversion_timestamp"].max() - df["timestamp"].max()) / 86400.0),
            "within_1_day_rate": float("nan"),
            "within_7_day_rate": float("nan"),
        }
    )
    summary = pd.DataFrame(rows)
    summary.to_csv(out_csv, index=False)
    return summary


def compute_value_arrays(train: pd.DataFrame, test: pd.DataFrame, cpo_clip_quantile: float) -> dict[str, np.ndarray]:
    tables = fit_value_tables(train, cpo_clip_quantile)
    campaign_value = tables["campaign_value"]
    campaign_cost = tables["campaign_cost"]
    estimated_value = test["campaign"].map(campaign_value).fillna(tables["global_value"]).to_numpy(dtype=np.float32)
    estimated_cost = test["campaign"].map(campaign_cost).fillna(tables["global_cost"]).to_numpy(dtype=np.float32)
    realized_value = np.clip(test["cpo"].to_numpy(dtype=np.float32), 0.0, float(tables["cpo_clip"]))
    cost = test["cost"].to_numpy(dtype=np.float32)
    return {
        "estimated_value": estimated_value,
        "estimated_cost": estimated_cost,
        "realized_value": realized_value,
        "cost": cost,
    }


def make_scores(pred: pd.DataFrame, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    p_click = pred["p_click"].to_numpy(dtype=np.float32)
    p_attr = pred["p_attribution"].to_numpy(dtype=np.float32)
    return {
        "ctr": p_click,
        "attr": p_attr,
        "utility": p_attr * values["estimated_value"] - values["estimated_cost"],
    }


def decile_lift(
    test: pd.DataFrame,
    pred: pd.DataFrame,
    values: dict[str, np.ndarray],
    out_csv: Path,
    out_png: Path,
) -> pd.DataFrame:
    y = test["attribution"].to_numpy(dtype=np.float32)
    base_rate = float(y.mean())
    realized_utility = y * values["realized_value"] - values["cost"]
    scores = make_scores(pred, values)
    rows = []
    for score_name, score in scores.items():
        order = np.argsort(-score)
        edges = np.linspace(0, len(order), 11, dtype=int)
        for i in range(10):
            idx = order[edges[i] : edges[i + 1]]
            attr_rate = float(y[idx].mean())
            rows.append(
                {
                    "score": score_name,
                    "decile": i + 1,
                    "rows": int(len(idx)),
                    "attr_rate": attr_rate,
                    "lift": attr_rate / base_rate,
                    "utility_avg": float(realized_utility[idx].mean()),
                    "captured_attr": int(y[idx].sum()),
                    "captured_attr_rate": float(y[idx].sum() / max(y.sum(), 1.0)),
                }
            )
    deciles = pd.DataFrame(rows)
    deciles.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for score_name, group in deciles.groupby("score"):
        group = group.sort_values("decile")
        ax.plot(group["decile"], group["lift"], marker="o", label=score_name)
    ax.set_xlabel("Rank decile (1 = highest score)")
    ax.set_ylabel("Attribution lift")
    ax.set_title("Decile lift across the full held-out test split")
    ax.grid(alpha=0.25)
    ax.legend(title="Score")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return deciles


def calibration(pred: pd.DataFrame, y: np.ndarray, out_csv: Path, out_png: Path, bins: int = 10) -> pd.DataFrame:
    score = pred["p_attribution"].to_numpy(dtype=np.float32)
    order = np.argsort(score)
    edges = np.linspace(0, len(order), bins + 1, dtype=int)
    rows = []
    for i in range(bins):
        idx = order[edges[i] : edges[i + 1]]
        rows.append(
            {
                "bin": i + 1,
                "rows": int(len(idx)),
                "score_min": float(score[idx].min()),
                "score_max": float(score[idx].max()),
                "mean_pred": float(score[idx].mean()),
                "observed_rate": float(y[idx].mean()),
                "abs_error": float(abs(score[idx].mean() - y[idx].mean())),
            }
        )
    cal = pd.DataFrame(rows)
    cal.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot(cal["mean_pred"], cal["observed_rate"], marker="o", label="Observed")
    lo = min(cal["mean_pred"].min(), cal["observed_rate"].min())
    hi = max(cal["mean_pred"].max(), cal["observed_rate"].max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#777777", label="Perfect")
    ax.set_xlabel("Mean predicted attribution probability")
    ax.set_ylabel("Observed attribution rate")
    ax.set_title("Attribution calibration by score decile")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return cal


def campaign_slices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    pred: pd.DataFrame,
    out_csv: Path,
) -> pd.DataFrame:
    train_counts = train["campaign"].value_counts()
    p50 = float(train_counts.quantile(0.50))
    p90 = float(train_counts.quantile(0.90))
    test_counts = test["campaign"].map(train_counts).fillna(0).to_numpy(dtype=np.float32)
    y = test["attribution"].to_numpy(dtype=np.float32)
    score = pred["p_attribution"].to_numpy(dtype=np.float32)
    buckets = {
        "unseen": test_counts == 0,
        "tail": (test_counts > 0) & (test_counts <= p50),
        "mid": (test_counts > p50) & (test_counts <= p90),
        "head": test_counts > p90,
    }
    rows = []
    for name, mask in buckets.items():
        if not mask.any():
            continue
        y_slice = y[mask]
        score_slice = score[mask]
        order = np.argsort(-score_slice)
        k = max(1, int(len(score_slice) * 0.05))
        top = order[:k]
        rows.append(
            {
                "campaign_bucket": name,
                "rows": int(mask.sum()),
                "attr_positives": int(y_slice.sum()),
                "attr_rate": float(y_slice.mean()),
                "attr_pr_auc": safe_auc(average_precision_score, y_slice, score_slice),
                "attr_roc_auc": safe_auc(roc_auc_score, y_slice, score_slice),
                "top5_attr_rate": float(y_slice[top].mean()),
                "top5_lift": float(y_slice[top].mean() / max(y_slice.mean(), 1e-12)),
            }
        )
    slices = pd.DataFrame(rows)
    slices.to_csv(out_csv, index=False)
    return slices


def topk_overlap(
    pred: pd.DataFrame,
    values: dict[str, np.ndarray],
    out_csv: Path,
    fracs: tuple[float, ...] = (0.01, 0.05, 0.10),
) -> pd.DataFrame:
    scores = make_scores(pred, values)
    pairs = [("ctr", "attr"), ("ctr", "utility"), ("attr", "utility")]
    rows = []
    for frac in fracs:
        k = max(1, int(len(pred) * frac))
        selected = {name: set(np.argsort(-score)[:k].tolist()) for name, score in scores.items()}
        for left, right in pairs:
            inter = len(selected[left] & selected[right])
            union = len(selected[left] | selected[right])
            rows.append(
                {
                    "top_frac": frac,
                    "left_score": left,
                    "right_score": right,
                    "intersection": inter,
                    "jaccard": inter / union,
                    "left_overlap_rate": inter / k,
                }
            )
    overlap = pd.DataFrame(rows)
    overlap.to_csv(out_csv, index=False)
    return overlap


def utility_sensitivity(
    test: pd.DataFrame,
    pred: pd.DataFrame,
    values: dict[str, np.ndarray],
    out_csv: Path,
    out_png: Path,
    multipliers: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
) -> pd.DataFrame:
    y = test["attribution"].to_numpy(dtype=np.float32)
    p_attr = pred["p_attribution"].to_numpy(dtype=np.float32)
    p_click = pred["p_click"].to_numpy(dtype=np.float32)
    rows = []
    for multiplier in multipliers:
        realized_utility = y * (multiplier * values["realized_value"]) - values["cost"]
        scores = {
            "ctr": p_click,
            "attr": p_attr,
            "utility": p_attr * (multiplier * values["estimated_value"]) - values["estimated_cost"],
        }
        for score_name, score in scores.items():
            k = max(1, int(len(score) * 0.05))
            idx = np.argsort(-score)[:k]
            rows.append(
                {
                    "value_multiplier": multiplier,
                    "score": score_name,
                    "top_frac": 0.05,
                    "attr_rate": float(y[idx].mean()),
                    "utility_avg": float(realized_utility[idx].mean()),
                    "utility_sum": float(realized_utility[idx].sum()),
                }
            )
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for score_name, group in sensitivity.groupby("score"):
        group = group.sort_values("value_multiplier")
        ax.plot(group["value_multiplier"], group["utility_avg"], marker="o", label=score_name)
    ax.set_xlabel("Conversion value multiplier")
    ax.set_ylabel("Top 5% average utility proxy")
    ax.set_title("Utility sensitivity to value assumptions")
    ax.grid(alpha=0.25)
    ax.legend(title="Score")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return sensitivity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/runs/final_full_chrono_70_15_15_e3"))
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    table_dir = run_dir / "tables"
    figure_dir = run_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_json(run_dir / "config.json")
    raw_path = Path(cfg["data"]["raw_path"])
    max_rows = cfg["data"].get("max_rows")
    df = load_raw(raw_path, max_rows=int(max_rows) if max_rows else None)
    splits = chronological_split(df, float(cfg["data"]["split"]["train"]), float(cfg["data"]["split"]["val"]))

    metrics = pd.read_csv(table_dir / "metrics.csv")
    selected_model = metrics[metrics["split"] == "val"].sort_values("attr_pr_auc", ascending=False).iloc[0]["model"]
    pred_path = Path("outputs") / "predictions" / run_dir.name / f"{selected_model}_test.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing saved prediction file: {pred_path}")
    pred = pd.read_parquet(pred_path)
    test = splits["test"].reset_index(drop=True)
    train = splits["train"].reset_index(drop=True)
    values = compute_value_arrays(train, test, float(cfg["features"]["cpo_clip_quantile"]))
    y = test["attribution"].to_numpy(dtype=np.float32)

    temporal_drift(df, table_dir / "temporal_drift.csv", figure_dir / "temporal_drift.png")
    history_summary(df, table_dir / "history_summary.csv")
    delay_summary(df, table_dir / "delay_summary.csv")
    decile_lift(test, pred, values, table_dir / "decile_lift.csv", figure_dir / "decile_lift.png")
    calibration(pred, y, table_dir / "calibration.csv", figure_dir / "calibration.png")
    campaign_slices(train, test, pred, table_dir / "campaign_slices.csv")
    topk_overlap(pred, values, table_dir / "topk_overlap.csv")
    utility_sensitivity(
        test,
        pred,
        values,
        table_dir / "utility_sensitivity.csv",
        figure_dir / "utility_sensitivity.png",
    )

    print(f"Diagnostics complete for {selected_model}: {run_dir}")


if __name__ == "__main__":
    main()
