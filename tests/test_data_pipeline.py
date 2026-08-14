import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from criteo_project.constants import COLUMNS
from criteo_project.data import (
    build_history_arrays,
    chronological_split,
    load_raw,
    prepare_splits,
    split_summary,
    validate_frame,
)


def make_frame(n=60):
    rows = []
    for i in range(n):
        uid = i % 4
        click = int(i % 5 == 0)
        attribution = int(i % 11 == 0)
        conversion = int(attribution or i % 13 == 0)
        rows.append(
            {
                "timestamp": i,
                "uid": uid,
                "campaign": i % 7 + 1,
                "conversion": conversion,
                "conversion_timestamp": i + 10 if conversion else -1,
                "conversion_id": i if conversion else -1,
                "attribution": attribution,
                "click": click,
                "click_pos": 0 if click and conversion else -1,
                "click_nb": 1 if click and conversion else -1,
                "cost": 0.001 * (1 + i % 3),
                "cpo": 0.1 + 0.01 * (i % 4),
                "time_since_last_click": -1 if i % 3 == 0 else i * 10,
                **{f"cat{j}": (i + j) % 17 for j in range(1, 10)},
            }
        )
    return pd.DataFrame(rows)[COLUMNS]


def test_load_validate_and_split(tmp_path):
    raw_path = tmp_path / "sample.tsv.gz"
    frame = make_frame()
    with gzip.open(raw_path, "wt") as handle:
        frame.to_csv(handle, sep="\t", index=False)

    loaded = load_raw(raw_path)
    summary = validate_frame(loaded)
    assert summary["rows"] == len(frame)
    assert summary["timestamp_sorted"] is True

    splits = chronological_split(loaded, 0.7, 0.15)
    stats = split_summary(splits)
    assert list(stats["split"]) == ["train", "val", "test"]
    assert splits["train"]["timestamp"].max() <= splits["val"]["timestamp"].min()
    assert splits["val"]["timestamp"].max() <= splits["test"]["timestamp"].min()


def test_prepare_splits_excludes_leakage_and_builds_history():
    frame = make_frame()
    splits = chronological_split(frame, 0.7, 0.15)
    prepared, metadata = prepare_splits(
        splits,
        hash_bins=128,
        use_logged_cost_feature=True,
        cpo_clip_quantile=0.99,
    )

    assert "conversion" in metadata["excluded_leakage_columns"]
    assert "attribution" in metadata["excluded_leakage_columns"]
    assert prepared["train"].cat.shape[1] == 10
    assert prepared["train"].dense.shape[1] == 3
    assert np.isfinite(prepared["test"].realized_utility).all()

    train = prepared["train"]
    history = build_history_arrays(train.frame, train.cat[:, 0], k=3)
    first_uid = train.frame.loc[0, "uid"]
    assert history["hist_mask"][0].sum() == 0
    later_same_uid = train.frame.index[train.frame["uid"] == first_uid][1]
    assert history["hist_mask"][later_same_uid].sum() == 1
