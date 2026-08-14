#!/usr/bin/env python3
"""Download the Criteo attribution dataset from a public mirror."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://huggingface.co/datasets/criteo/criteo-attribution-dataset/resolve/main/criteo_attribution_dataset.tsv.gz"


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 0:
        print(f"Dataset already exists: {output} ({output.stat().st_size:,} bytes)")
        return

    tmp = output.with_suffix(output.suffix + ".part")
    print(f"Downloading {url}")
    print(f"Target: {output}")

    last_pct = {"value": -1}

    def hook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded / total_size * 100
        pct_int = int(pct)
        if pct_int == last_pct["value"] and downloaded < total_size:
            return
        last_pct["value"] = pct_int
        sys.stdout.write(f"\r{downloaded / 1e6:,.1f} MB / {total_size / 1e6:,.1f} MB ({pct:5.1f}%)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    print()
    tmp.rename(output)
    print(f"Saved {output} ({output.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=Path("data/criteo_attribution_dataset.tsv.gz"))
    args = parser.parse_args()
    download(args.url, args.output)


if __name__ == "__main__":
    main()
