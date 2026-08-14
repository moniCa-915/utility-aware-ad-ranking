#!/usr/bin/env python3
"""Run the full Criteo project experiment pipeline."""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from criteo_project.data import (  # noqa: E402
    build_history_arrays,
    chronological_split,
    load_raw,
    prepare_splits,
    save_json,
    split_summary,
    validate_frame,
)
from criteo_project.models import GRUMTL, DeepFM, EmbeddingMLP, LinearMTL  # noqa: E402
from criteo_project.plots import save_architecture, save_model_comparison, save_topk_lift, save_utility  # noqa: E402
from criteo_project.train_eval import (  # noqa: E402
    campaign_prior_predictions,
    choose_device,
    predict,
    prediction_metrics,
    prior_predictions,
    ranking_metrics,
    seed_everything,
    train_model,
)


def load_config(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def write_latest(run_dir: Path) -> None:
    latest = run_dir.parent / "latest"
    if latest.exists() or latest.is_symlink():
        if latest.is_symlink() or latest.is_file():
            latest.unlink()
        else:
            shutil.rmtree(latest)
    try:
        latest.symlink_to(run_dir.name)
    except OSError:
        shutil.copytree(run_dir, latest)


def evaluate_and_store(model_name, probs, prepared, topk_fracs, all_metrics, all_rankings, pred_dir):
    pred_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ["val", "test"]:
        split = prepared[split_name]
        metrics = prediction_metrics(split.y, probs[split_name])
        rank_flat, rank_df = ranking_metrics(split, probs[split_name], topk_fracs)
        row = {"model": model_name, "split": split_name}
        row.update(metrics)
        row.update(rank_flat)
        all_metrics.append(row)
        rank_df.insert(0, "split", split_name)
        rank_df.insert(0, "model", model_name)
        all_rankings.append(rank_df)
        pd.DataFrame(
            {
                "p_click": probs[split_name][:, 0],
                "p_attribution": probs[split_name][:, 1],
            }
        ).to_parquet(pred_dir / f"{model_name}_{split_name}.parquet", index=False)


def flush_outputs(all_metrics, all_rankings, training_records, table_dir):
    if all_metrics:
        pd.DataFrame(all_metrics).to_csv(table_dir / "metrics.csv", index=False)
    if all_rankings:
        pd.concat(all_rankings, ignore_index=True).to_csv(table_dir / "ranking_metrics.csv", index=False)
    if training_records:
        pd.DataFrame(training_records).to_json(table_dir / "training_records.json", orient="records", indent=2)


def load_existing_outputs(table_dir):
    metrics_path = table_dir / "metrics.csv"
    ranking_path = table_dir / "ranking_metrics.csv"
    training_path = table_dir / "training_records.json"
    all_metrics = []
    all_rankings = []
    training_records = []
    completed = set()
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)
        all_metrics = metrics_df.to_dict(orient="records")
        completed = set(
            model
            for model, group in metrics_df.groupby("model")
            if {"val", "test"}.issubset(set(group["split"]))
        )
    if ranking_path.exists():
        all_rankings = [pd.read_csv(ranking_path)]
    if training_path.exists():
        training_records = pd.read_json(training_path).to_dict(orient="records")
    return all_metrics, all_rankings, training_records, completed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--raw-path", type=Path)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--models", default=None, help="Comma-separated model keys to run.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.raw_path is not None:
        cfg["data"]["raw_path"] = str(args.raw_path)
    if args.max_rows is not None:
        cfg["data"]["max_rows"] = args.max_rows
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.models:
        requested = set(x.strip() for x in args.models.split(",") if x.strip())
        model_flags = {
            "prior": "run_prior",
            "campaign_prior": "run_campaign_prior",
            "linear_mtl": "run_linear",
            "embedding_mlp_mtl": "run_mlp",
            "deepfm_mtl": "run_deepfm",
            "gru_k10_mtl": "run_gru_k10",
            "gru_k30_mtl": "run_gru_k30",
            "gru_k10_attr_only": "run_gru_k10_attr_only",
        }
        for flag in model_flags.values():
            cfg["experiments"][flag] = False
        for key in requested:
            if key not in model_flags:
                raise ValueError(f"Unknown model key in --models: {key}")
            cfg["experiments"][model_flags[key]] = True

    label = cfg["data"].get("run_label") or "run"
    run_id = args.run_id or f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path("outputs") / "runs" / run_id
    table_dir = run_dir / "tables"
    figure_dir = run_dir / "figures"
    pred_dir = Path("outputs") / "predictions" / run_id
    checkpoint_dir = Path("outputs") / "checkpoints" / run_id
    for path in [table_dir, figure_dir, pred_dir, checkpoint_dir]:
        path.mkdir(parents=True, exist_ok=True)

    seed_everything(int(cfg["training"]["seed"]))
    device = choose_device(str(cfg["training"]["device"]))
    print(f"Using device: {device}")

    raw_path = Path(cfg["data"]["raw_path"])
    max_rows = cfg["data"].get("max_rows")
    df = load_raw(raw_path, max_rows=int(max_rows) if max_rows else None)
    data_summary = validate_frame(df)
    splits_raw = chronological_split(df, float(cfg["data"]["split"]["train"]), float(cfg["data"]["split"]["val"]))
    split_stats = split_summary(splits_raw)
    prepared, feature_metadata = prepare_splits(
        splits_raw,
        hash_bins=int(cfg["features"]["hash_bins"]),
        use_logged_cost_feature=bool(cfg["features"]["use_logged_cost_feature"]),
        cpo_clip_quantile=float(cfg["features"]["cpo_clip_quantile"]),
    )

    save_json(run_dir / "config.json", cfg)
    save_json(run_dir / "data_summary.json", data_summary)
    save_json(run_dir / "feature_metadata.json", feature_metadata)
    split_stats.to_csv(table_dir / "split_summary.csv", index=False)

    num_fields = prepared["train"].cat.shape[1]
    dense_dim = prepared["train"].dense.shape[1]
    hash_bins = int(cfg["features"]["hash_bins"])
    embed_dim = int(cfg["training"]["embed_dim"])
    hidden_dims = [int(x) for x in cfg["training"]["hidden_dims"]]
    batch_size = int(cfg["training"]["batch_size"])
    epochs = int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["learning_rate"])
    wd = float(cfg["training"]["weight_decay"])
    topk_fracs = [float(x) for x in cfg["evaluation"]["topk_fracs"]]

    all_metrics, all_rankings, training_records, completed_models = load_existing_outputs(table_dir)
    if completed_models:
        print(f"Resuming run; completed models: {sorted(completed_models)}")

    if cfg["experiments"].get("run_prior", True) and "prior" not in completed_models:
        probs = {
            "val": prior_predictions(prepared["train"], prepared["val"]),
            "test": prior_predictions(prepared["train"], prepared["test"]),
        }
        evaluate_and_store("prior", probs, prepared, topk_fracs, all_metrics, all_rankings, pred_dir)
        flush_outputs(all_metrics, all_rankings, training_records, table_dir)

    if cfg["experiments"].get("run_campaign_prior", True) and "campaign_prior" not in completed_models:
        probs = {
            "val": campaign_prior_predictions(prepared["train"], prepared["val"]),
            "test": campaign_prior_predictions(prepared["train"], prepared["test"]),
        }
        evaluate_and_store("campaign_prior", probs, prepared, topk_fracs, all_metrics, all_rankings, pred_dir)
        flush_outputs(all_metrics, all_rankings, training_records, table_dir)

    experiments = []
    if cfg["experiments"].get("run_linear", True):
        experiments.append(("linear_mtl", LinearMTL(num_fields, hash_bins, dense_dim), None, "multi"))
    if cfg["experiments"].get("run_mlp", True):
        experiments.append(
            ("embedding_mlp_mtl", EmbeddingMLP(num_fields, hash_bins, dense_dim, embed_dim, hidden_dims), None, "multi")
        )
    if cfg["experiments"].get("run_deepfm", True):
        experiments.append(
            ("deepfm_mtl", DeepFM(num_fields, hash_bins, dense_dim, embed_dim, hidden_dims), None, "multi")
        )

    if cfg["experiments"].get("run_gru_k10", True):
        experiments.append(
            ("gru_k10_mtl", GRUMTL(num_fields, hash_bins, dense_dim, embed_dim, hidden_dims), 10, "multi")
        )
    if cfg["experiments"].get("run_gru_k30", True):
        experiments.append(
            ("gru_k30_mtl", GRUMTL(num_fields, hash_bins, dense_dim, embed_dim, hidden_dims), 30, "multi")
        )
    if cfg["experiments"].get("run_gru_k10_attr_only", True):
        experiments.append(
            ("gru_k10_attr_only", GRUMTL(num_fields, hash_bins, dense_dim, embed_dim, hidden_dims), 10, "attr_only")
        )

    for model_name, model, hist_k, task_mode in experiments:
        if model_name in completed_models:
            print(f"\nSkipping completed model {model_name}")
            continue
        print(f"\nTraining {model_name}")
        history = None
        if hist_k:
            print(f"Building history arrays for K={hist_k}")
            history = {
                name: build_history_arrays(split.frame, split.cat[:, 0], hist_k) for name, split in prepared.items()
            }
        train_hist = history.get("train") if history else None
        val_hist = history.get("val") if history else None
        test_hist = history.get("test") if history else None
        train_info = train_model(
            model,
            prepared["train"],
            prepared["val"],
            train_hist,
            val_hist,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=lr,
            weight_decay=wd,
            device=device,
            task_mode=task_mode,
        )
        train_info.update({"model": model_name, "history_k": hist_k or 0, "task_mode": task_mode})
        training_records.append(train_info)
        if bool(cfg["training"].get("save_checkpoints", False)):
            torch.save(model.state_dict(), checkpoint_dir / f"{model_name}.pt")
        probs = {
            "val": predict(model, prepared["val"], val_hist, batch_size=batch_size, device=device),
            "test": predict(model, prepared["test"], test_hist, batch_size=batch_size, device=device),
        }
        evaluate_and_store(model_name, probs, prepared, topk_fracs, all_metrics, all_rankings, pred_dir)
        flush_outputs(all_metrics, all_rankings, training_records, table_dir)
        del model
        del probs
        if history is not None:
            del history
        torch.cuda.empty_cache()

    metrics_df = pd.DataFrame(all_metrics)
    ranking_df = pd.concat(all_rankings, ignore_index=True)
    flush_outputs(all_metrics, all_rankings, training_records, table_dir)

    test_metrics = metrics_df[metrics_df["split"] == "test"].copy()
    save_model_comparison(test_metrics, figure_dir / "model_comparison.png")
    best_model = test_metrics.sort_values("attr_pr_auc", ascending=False).iloc[0]["model"]
    best_ranking = ranking_df[(ranking_df["split"] == "test") & (ranking_df["model"] == best_model)]
    save_topk_lift(best_ranking, figure_dir / "topk_lift.png")
    save_utility(best_ranking, figure_dir / "utility.png")
    save_architecture(figure_dir / "architecture.png")

    write_latest(run_dir)
    print(f"\nRun complete: {run_dir}")
    print(f"Best test attribution PR-AUC model: {best_model}")


if __name__ == "__main__":
    main()
