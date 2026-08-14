import gzip
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from criteo_project.constants import COLUMNS  # noqa: E402


def make_frame(n=600):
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


@pytest.mark.parametrize("device", ["auto"])
def test_run_experiments_end_to_end(tmp_path, device):
    raw_path = tmp_path / "sample.tsv.gz"
    with gzip.open(raw_path, "wt") as handle:
        make_frame().to_csv(handle, sep="\t", index=False)

    run_id = f"ci_smoke_{uuid.uuid4().hex[:8]}"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_experiments.py"),
        "--raw-path",
        str(raw_path),
        "--max-rows",
        "600",
        "--epochs",
        "1",
        "--run-id",
        run_id,
        "--models",
        "prior,linear_mtl",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]

    run_dir = ROOT / "outputs" / "runs" / run_id
    pred_dir = ROOT / "outputs" / "predictions" / run_id
    try:
        metrics = pd.read_csv(run_dir / "tables" / "metrics.csv")
        models = set(metrics["model"].unique())
        assert {"prior", "linear_mtl"}.issubset(models)
        assert {"val", "test"}.issubset(set(metrics["split"].unique()))
        assert (run_dir / "figures" / "model_comparison.png").exists()
        assert (run_dir / "figures" / "architecture.png").exists()
        assert (run_dir / "config.json").exists()
        assert (pred_dir / "linear_mtl_test.parquet").exists()
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
        shutil.rmtree(pred_dir, ignore_errors=True)
