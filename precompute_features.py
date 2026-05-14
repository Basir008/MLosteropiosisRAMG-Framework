#!/usr/bin/env python3
"""Bulk radiomics extraction helper."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.radiomics_extractor import RadiomicsExtractor


def load_cfg(cfg_path: Path) -> dict:
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def infer_image_path(row: pd.Series, image_dir: Path) -> Path:
    for candidate in ("image", "filename", "filepath", "image_path"):
        if candidate in row and isinstance(row[candidate], str):
            cand_path = Path(str(row[candidate]))
            if cand_path.is_file():
                return cand_path
            alt = image_dir / cand_path.name
            if alt.is_file():
                return alt
    raise ValueError("Unable to resolve image path")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()

    cfg = load_cfg(Path(args.config))
    manifest = pd.read_csv(cfg["paths"]["data_csv"])
    image_dir = Path(cfg["paths"]["image_dir"])

    extractor = RadiomicsExtractor(cfg)

    failures = []
    for _, row in tqdm(manifest.iterrows(), total=len(manifest)):
        try:
            path = infer_image_path(row, image_dir)
            extractor.extract_or_load(path, save=True)
        except Exception as exc:
            failures.append(f"{exc}\t{row.to_dict()}")

    fail_path = Path(cfg["paths"]["cache_dir"]) / "failed_images.txt"
    fail_path.write_text("\n".join(failures), encoding="utf-8")


if __name__ == "__main__":
    main()

