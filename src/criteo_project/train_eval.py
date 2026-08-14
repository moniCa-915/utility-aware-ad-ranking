"""Training, prediction, and ranking metrics."""

from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import SplitData


class CriteoTensorDataset(Dataset):
    def __init__(self, split: SplitData, history: dict[str, np.ndarray] | None = None):
        self.cat = split.cat
        self.dense = split.dense
        self.y = split.y
        self.history = history

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        item = {
            "cat": torch.as_tensor(self.cat[idx], dtype=torch.long),
            "dense": torch.as_tensor(self.dense[idx], dtype=torch.float32),
            "y": torch.as_tensor(self.y[idx], dtype=torch.float32),
        }
        if self.history is not None:
            item["hist_campaign"] = torch.as_tensor(self.history["hist_campaign"][idx], dtype=torch.long)
            item["hist_click"] = torch.as_tensor(self.history["hist_click"][idx], dtype=torch.float32)
            item["hist_attr"] = torch.as_tensor(self.history["hist_attr"][idx], dtype=torch.float32)
            item["hist_mask"] = torch.as_tensor(self.history["hist_mask"][idx], dtype=torch.float32)
        return item


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_pos_weight(y_train: np.ndarray, task_mode: str) -> torch.Tensor:
    weights = []
    for idx in range(y_train.shape[1]):
        positives = float(y_train[:, idx].sum())
        negatives = float(len(y_train) - positives)
        weights.append(negatives / max(positives, 1.0))
    tensor = torch.tensor(weights, dtype=torch.float32)
    if task_mode == "attr_only":
        tensor[0] = 0.0
    return tensor


def batch_history(batch: dict[str, torch.Tensor], device: torch.device):
    if "hist_campaign" not in batch:
        return None
    return (
        batch["hist_campaign"].to(device),
        batch["hist_click"].to(device),
        batch["hist_attr"].to(device),
        batch["hist_mask"].to(device),
    )


def compute_loss(logits: torch.Tensor, y: torch.Tensor, criterion: nn.Module, task_mode: str) -> torch.Tensor:
    if task_mode == "attr_only":
        return criterion(logits[:, 1:2], y[:, 1:2])
    if task_mode == "click_only":
        return criterion(logits[:, 0:1], y[:, 0:1])
    return criterion(logits, y)


def train_model(
    model: nn.Module,
    train_split: SplitData,
    val_split: SplitData,
    train_history: dict[str, np.ndarray] | None,
    val_history: dict[str, np.ndarray] | None,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
    task_mode: str = "multi",
) -> dict[str, object]:
    model.to(device)
    if task_mode == "attr_only":
        pos_weight = make_pos_weight(train_split.y, task_mode)[1:2].to(device)
    elif task_mode == "click_only":
        pos_weight = make_pos_weight(train_split.y, task_mode)[0:1].to(device)
    else:
        pos_weight = make_pos_weight(train_split.y, task_mode).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    train_loader = DataLoader(
        CriteoTensorDataset(train_split, train_history),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        CriteoTensorDataset(val_split, val_history),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    history_rows = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            cat = batch["cat"].to(device)
            dense = batch["dense"].to(device)
            y = batch["y"].to(device)
            logits = model(cat, dense, batch_history(batch, device))
            loss = compute_loss(logits, y, criterion, task_mode)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        val_eval = evaluate_loader(model, val_loader, criterion, device, task_mode)
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_eval["loss"],
                "val_click_pr_auc": val_eval["metrics"]["click_pr_auc"],
                "val_attr_pr_auc": val_eval["metrics"]["attr_pr_auc"],
                "val_click_roc_auc": val_eval["metrics"]["click_roc_auc"],
                "val_attr_roc_auc": val_eval["metrics"]["attr_roc_auc"],
            }
        )

    return {
        "train_history": history_rows,
        "training_seconds": time.time() - start,
        "device": str(device),
        "pos_weight": pos_weight.detach().cpu().numpy().tolist(),
    }


def evaluate_loss(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, task_mode: str
) -> float:
    return evaluate_loader(model, loader, criterion, device, task_mode)["loss"]


def evaluate_loader(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, task_mode: str
) -> dict[str, object]:
    model.eval()
    losses = []
    probs = []
    labels = []
    with torch.no_grad():
        for batch in loader:
            cat = batch["cat"].to(device)
            dense = batch["dense"].to(device)
            y = batch["y"].to(device)
            logits = model(cat, dense, batch_history(batch, device))
            losses.append(float(compute_loss(logits, y, criterion, task_mode).detach().cpu()))
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            probs.append(prob)
            labels.append(batch["y"].numpy())
    probs_array = np.concatenate(probs, axis=0)
    labels_array = np.concatenate(labels, axis=0)
    return {
        "loss": float(np.mean(losses)),
        "metrics": prediction_metrics(labels_array, probs_array),
    }


def predict(
    model: nn.Module,
    split: SplitData,
    history: dict[str, np.ndarray] | None,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    loader = DataLoader(CriteoTensorDataset(split, history), batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            cat = batch["cat"].to(device)
            dense = batch["dense"].to(device)
            logits = model(cat, dense, batch_history(batch, device))
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(probs, axis=0)


def safe_metric(metric_fn, y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(metric_fn(y_true, y_score))
    except Exception:
        return float("nan")


def prediction_metrics(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    metrics = {
        "click_pr_auc": safe_metric(average_precision_score, y[:, 0], probs[:, 0]),
        "attr_pr_auc": safe_metric(average_precision_score, y[:, 1], probs[:, 1]),
        "click_roc_auc": safe_metric(roc_auc_score, y[:, 0], probs[:, 0]),
        "attr_roc_auc": safe_metric(roc_auc_score, y[:, 1], probs[:, 1]),
    }
    for idx, name in enumerate(["click", "attr"]):
        try:
            metrics[f"{name}_log_loss"] = float(log_loss(y[:, idx], clipped[:, idx], labels=[0, 1]))
        except Exception:
            metrics[f"{name}_log_loss"] = float("nan")
    return metrics


def ranking_metrics(
    split: SplitData,
    probs: np.ndarray,
    topk_fracs: Iterable[float],
) -> tuple[dict[str, float], pd.DataFrame]:
    scores = {
        "ctr": probs[:, 0],
        "attr": probs[:, 1],
        "utility": probs[:, 1] * split.estimated_value - split.estimated_cost,
    }
    y_attr = split.y[:, 1]
    base_rate = float(np.mean(y_attr))
    rows = []
    flat_metrics: dict[str, float] = {}
    for score_name, score in scores.items():
        order = np.argsort(-score)
        for frac in topk_fracs:
            k = max(1, int(len(score) * float(frac)))
            selected = order[:k]
            attr_rate = float(y_attr[selected].mean())
            utility_sum = float(split.realized_utility[selected].sum())
            utility_avg = float(split.realized_utility[selected].mean())
            lift = attr_rate / base_rate if base_rate > 0 else float("nan")
            label = f"{score_name}_top_{int(frac * 100)}"
            flat_metrics[f"{label}_attr_rate"] = attr_rate
            flat_metrics[f"{label}_lift"] = lift
            flat_metrics[f"{label}_utility_sum"] = utility_sum
            flat_metrics[f"{label}_utility_avg"] = utility_avg
            rows.append(
                {
                    "score": score_name,
                    "top_frac": frac,
                    "k": k,
                    "attr_rate": attr_rate,
                    "lift": lift,
                    "utility_sum": utility_sum,
                    "utility_avg": utility_avg,
                }
            )
    return flat_metrics, pd.DataFrame(rows)


def prior_predictions(train: SplitData, split: SplitData) -> np.ndarray:
    rates = train.y.mean(axis=0)
    return np.repeat(rates.reshape(1, 2), len(split.y), axis=0)


def campaign_prior_predictions(train: SplitData, split: SplitData, alpha: float = 100.0) -> np.ndarray:
    """Smoothed campaign-level click/attribution rates fit on train only."""
    train_frame = train.frame[["campaign"]].copy()
    train_frame["click"] = train.y[:, 0]
    train_frame["attribution"] = train.y[:, 1]
    global_rates = train.y.mean(axis=0)
    grouped = train_frame.groupby("campaign").agg(
        rows=("campaign", "size"),
        click_sum=("click", "sum"),
        attr_sum=("attribution", "sum"),
    )
    grouped["p_click"] = (grouped["click_sum"] + alpha * global_rates[0]) / (grouped["rows"] + alpha)
    grouped["p_attr"] = (grouped["attr_sum"] + alpha * global_rates[1]) / (grouped["rows"] + alpha)
    p_click = split.frame["campaign"].map(grouped["p_click"]).fillna(float(global_rates[0])).to_numpy(dtype=np.float32)
    p_attr = split.frame["campaign"].map(grouped["p_attr"]).fillna(float(global_rates[1])).to_numpy(dtype=np.float32)
    return np.stack([p_click, p_attr], axis=1)
