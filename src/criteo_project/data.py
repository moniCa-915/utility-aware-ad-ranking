"""Data loading, validation, splitting, and feature construction."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CATEGORICAL_FEATURES, COLUMNS, LABEL_COLUMNS, LEAKAGE_COLUMNS


@dataclass
class SplitData:
    name: str
    frame: pd.DataFrame
    cat: np.ndarray
    dense: np.ndarray
    y: np.ndarray
    estimated_value: np.ndarray
    estimated_cost: np.ndarray
    realized_utility: np.ndarray


def detect_header(path: Path) -> bool:
    with gzip.open(path, "rt") as handle:
        first = handle.readline().strip().split("\t")
    return bool(first and first[0] == "timestamp")


def load_raw(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing raw dataset: {path}")

    has_header = detect_header(path)
    if has_header:
        df = pd.read_csv(path, sep="\t", compression="gzip", nrows=max_rows)
    else:
        df = pd.read_csv(
            path,
            sep="\t",
            compression="gzip",
            header=None,
            names=COLUMNS,
            nrows=max_rows,
        )

    missing = [col for col in COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    df = df[COLUMNS].copy()
    numeric_cols = [col for col in COLUMNS if col != "uid"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["uid"] = pd.to_numeric(df["uid"], errors="coerce").astype("int64")
    df = df.dropna().reset_index(drop=True)
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return df


def validate_frame(df: pd.DataFrame) -> dict[str, object]:
    if list(df.columns) != COLUMNS:
        raise ValueError("Column order does not match the expected schema.")
    timestamp_sorted = bool(df["timestamp"].is_monotonic_increasing)
    if not timestamp_sorted:
        raise ValueError("timestamp is not sorted after loading.")
    if not set(LABEL_COLUMNS).issubset(df.columns):
        raise ValueError("Missing label columns.")
    if not (df["attribution"] <= df["conversion"]).all():
        raise ValueError("Found rows where attribution > conversion.")

    summary: dict[str, object] = {
        "rows": int(len(df)),
        "timestamp_min": int(df["timestamp"].min()),
        "timestamp_max": int(df["timestamp"].max()),
        "conversion_timestamp_max": int(df["conversion_timestamp"].max()),
        "timestamp_sorted": timestamp_sorted,
        "click_rate": float(df["click"].mean()),
        "conversion_rate": float(df["conversion"].mean()),
        "attribution_rate": float(df["attribution"].mean()),
        "click_positives": int(df["click"].sum()),
        "conversion_positives": int(df["conversion"].sum()),
        "attribution_positives": int(df["attribution"].sum()),
        "uid_cardinality": int(df["uid"].nunique()),
        "campaign_cardinality": int(df["campaign"].nunique()),
    }
    for col in CATEGORICAL_FEATURES:
        summary[f"{col}_cardinality"] = int(df[col].nunique())
    for col in ["conversion_timestamp", "conversion_id", "click_pos", "click_nb", "time_since_last_click"]:
        summary[f"{col}_sentinel_minus1"] = int((df[col] == -1).sum())
    return summary


def chronological_split(df: pd.DataFrame, train_frac: float, val_frac: float) -> dict[str, pd.DataFrame]:
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    if not (0 < train_end < val_end < n):
        raise ValueError("Invalid split sizes.")
    return {
        "train": df.iloc[:train_end].reset_index(drop=True),
        "val": df.iloc[train_end:val_end].reset_index(drop=True),
        "test": df.iloc[val_end:].reset_index(drop=True),
    }


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, frame in splits.items():
        rows.append(
            {
                "split": name,
                "rows": len(frame),
                "timestamp_min": int(frame["timestamp"].min()),
                "timestamp_max": int(frame["timestamp"].max()),
                "click_pos": int(frame["click"].sum()),
                "click_rate": float(frame["click"].mean()),
                "conversion_pos": int(frame["conversion"].sum()),
                "conversion_rate": float(frame["conversion"].mean()),
                "attribution_pos": int(frame["attribution"].sum()),
                "attribution_rate": float(frame["attribution"].mean()),
            }
        )
    return pd.DataFrame(rows)


def stable_hash_frame(df: pd.DataFrame, hash_bins: int) -> np.ndarray:
    arrays: list[np.ndarray] = []
    for col in CATEGORICAL_FEATURES:
        values = col + "=" + df[col].astype("int64").astype(str)
        hashed = pd.util.hash_pandas_object(values, index=False).to_numpy(dtype=np.uint64)
        arrays.append((hashed % np.uint64(hash_bins)).astype(np.int64))
    return np.stack(arrays, axis=1)


def fit_dense_stats(train: pd.DataFrame, use_logged_cost_feature: bool) -> tuple[list[str], np.ndarray, np.ndarray]:
    dense_cols = ["time_since_last_click_log", "time_since_last_click_missing"]
    work = make_dense_raw(train, use_logged_cost_feature)
    if use_logged_cost_feature:
        dense_cols.append("cost_log")
    mean = work.mean(axis=0)
    std = work.std(axis=0)
    std[std < 1e-6] = 1.0
    return dense_cols, mean.astype(np.float32), std.astype(np.float32)


def make_dense_raw(df: pd.DataFrame, use_logged_cost_feature: bool) -> np.ndarray:
    t = df["time_since_last_click"].to_numpy(dtype=np.float32)
    missing = (t < 0).astype(np.float32)
    t_nonnegative = np.where(t < 0, 0.0, t)
    cols = [np.log1p(t_nonnegative), missing]
    if use_logged_cost_feature:
        cost = df["cost"].to_numpy(dtype=np.float32)
        cols.append(np.log1p(np.maximum(cost, 0.0)))
    return np.stack(cols, axis=1).astype(np.float32)


def transform_dense(df: pd.DataFrame, mean: np.ndarray, std: np.ndarray, use_logged_cost_feature: bool) -> np.ndarray:
    raw = make_dense_raw(df, use_logged_cost_feature)
    return ((raw - mean) / std).astype(np.float32)


def fit_value_tables(train: pd.DataFrame, cpo_clip_quantile: float) -> dict[str, object]:
    positives = train.loc[train["attribution"] == 1, "cpo"]
    if len(positives) == 0:
        cpo_clip = float(train["cpo"].quantile(cpo_clip_quantile))
        global_value = float(train["cpo"].mean())
    else:
        cpo_clip = float(positives.quantile(cpo_clip_quantile))
        global_value = float(np.clip(positives, 0, cpo_clip).mean())
    global_cost = float(train["cost"].mean())

    campaign_stats = train.groupby("campaign").agg(
        campaign_rows=("campaign", "size"),
        campaign_attr=("attribution", "sum"),
        campaign_cost=("cost", "mean"),
        campaign_cpo=("cpo", "mean"),
    )
    alpha = 50.0
    campaign_value = (
        campaign_stats["campaign_attr"] * campaign_stats["campaign_cpo"].clip(0, cpo_clip)
        + alpha * global_value
    ) / (campaign_stats["campaign_attr"] + alpha)

    return {
        "cpo_clip": cpo_clip,
        "global_value": global_value,
        "global_cost": global_cost,
        "campaign_value": campaign_value.to_dict(),
        "campaign_cost": campaign_stats["campaign_cost"].to_dict(),
    }


def map_estimates(df: pd.DataFrame, tables: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    campaign_value = tables["campaign_value"]
    campaign_cost = tables["campaign_cost"]
    global_value = float(tables["global_value"])
    global_cost = float(tables["global_cost"])
    cpo_clip = float(tables["cpo_clip"])

    estimated_value = df["campaign"].map(campaign_value).fillna(global_value).to_numpy(dtype=np.float32)
    estimated_cost = df["campaign"].map(campaign_cost).fillna(global_cost).to_numpy(dtype=np.float32)
    realized_value = np.clip(df["cpo"].to_numpy(dtype=np.float32), 0.0, cpo_clip)
    realized_utility = (
        df["attribution"].to_numpy(dtype=np.float32) * realized_value - df["cost"].to_numpy(dtype=np.float32)
    )
    return estimated_value, estimated_cost, realized_utility.astype(np.float32)


def prepare_splits(
    splits: dict[str, pd.DataFrame],
    hash_bins: int,
    use_logged_cost_feature: bool,
    cpo_clip_quantile: float,
) -> tuple[dict[str, SplitData], dict[str, object]]:
    dense_cols, mean, std = fit_dense_stats(splits["train"], use_logged_cost_feature)
    value_tables = fit_value_tables(splits["train"], cpo_clip_quantile)
    prepared: dict[str, SplitData] = {}
    for name, frame in splits.items():
        cat = stable_hash_frame(frame, hash_bins)
        dense = transform_dense(frame, mean, std, use_logged_cost_feature)
        y = frame[LABEL_COLUMNS].to_numpy(dtype=np.float32)
        estimated_value, estimated_cost, realized_utility = map_estimates(frame, value_tables)
        prepared[name] = SplitData(
            name=name,
            frame=frame,
            cat=cat,
            dense=dense,
            y=y,
            estimated_value=estimated_value,
            estimated_cost=estimated_cost,
            realized_utility=realized_utility,
        )

    metadata = {
        "dense_columns": dense_cols,
        "dense_mean": mean.tolist(),
        "dense_std": std.tolist(),
        "value_tables": {
            "cpo_clip": value_tables["cpo_clip"],
            "global_value": value_tables["global_value"],
            "global_cost": value_tables["global_cost"],
        },
        "feature_columns": CATEGORICAL_FEATURES + dense_cols,
        "excluded_leakage_columns": sorted(LEAKAGE_COLUMNS),
    }
    return prepared, metadata


def build_history_arrays(frame: pd.DataFrame, campaign_hash: np.ndarray, k: int) -> dict[str, np.ndarray]:
    n = len(frame)
    hist_campaign = np.zeros((n, k), dtype=np.int64)
    hist_click = np.zeros((n, k), dtype=np.float32)
    hist_attr = np.zeros((n, k), dtype=np.float32)
    hist_mask = np.zeros((n, k), dtype=np.float32)
    histories: dict[int, deque] = defaultdict(lambda: deque(maxlen=k))

    uids = frame["uid"].to_numpy(dtype=np.int64)
    clicks = frame["click"].to_numpy(dtype=np.float32)
    attrs = frame["attribution"].to_numpy(dtype=np.float32)
    for i, uid in enumerate(uids):
        hist = histories[int(uid)]
        if hist:
            items = list(hist)[-k:]
            offset = k - len(items)
            for j, (campaign, click, attr) in enumerate(items, start=offset):
                hist_campaign[i, j] = campaign
                hist_click[i, j] = click
                hist_attr[i, j] = attr
                hist_mask[i, j] = 1.0
        hist.append((int(campaign_hash[i]), float(clicks[i]), float(attrs[i])))

    return {
        "hist_campaign": hist_campaign,
        "hist_click": hist_click,
        "hist_attr": hist_attr,
        "hist_mask": hist_mask,
    }


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
