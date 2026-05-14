"""
kfold_train.py

Executes the full 5-fold stratified cross-validation training loop.

For each fold this script:
  1. Reads fold indices from results/kfold/fold_splits.json.
  2. Writes a temporary per-fold CSV (train / val / test subsets).
  3. Calls ``python train.py`` and ``python evaluate.py`` with
     appropriate ``--run-name`` flags.
  4. Collects metrics from each fold.
  5. Calls KFoldCrossValidator.aggregate_fold_results() and
     format_results_table() to produce the paper table.

Run after generating fold splits:
    python -m data.text_dataset          # build text cache once
    python experiments/kfold_train.py    # run all folds
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml

from data.kfold_trainer import KFoldCrossValidator


def _load_config(path: str = "config.yaml") -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _save_config(cfg: Dict[str, Any], path: str = "config.yaml") -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh, default_flow_style=False, allow_unicode=True)


def _run(cmd: List[str]) -> bool:
    print(f"\n  CMD: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    return result.returncode == 0


def run_kfold(config_path: str = "config.yaml") -> None:
    """Main entry-point for k-fold cross-validation training."""
    cfg      = _load_config(config_path)
    n_folds  = int(cfg.get("experiment", {}).get("kfold_n", 5))
    data_csv = cfg["paths"].get("combined_csv", cfg["paths"]["data_csv"])

    df = pd.read_csv(data_csv)
    print(f"Dataset: {len(df)} rows, {df['label'].value_counts().to_dict()}")

    kfold = KFoldCrossValidator(config_path, n_folds=n_folds)

    splits_path = Path("results") / "kfold" / "fold_splits.json"
    if splits_path.exists():
        print("Loading existing fold splits …")
        with splits_path.open(encoding="utf-8") as fh:
            splits = json.load(fh)
    else:
        splits = kfold.get_fold_splits(df)

    fold_metrics: List[Dict[str, Any]] = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="kfold_csv_"))

    original_cfg = _load_config(config_path)

    for split in splits:
        fold = split["fold"]
        print(f"\n{'='*55}")
        print(f"  FOLD {fold} / {n_folds}")
        print(f"{'='*55}")

        # Write fold-specific CSV files
        train_csv = str(tmp_dir / f"fold{fold}_train.csv")
        val_csv   = str(tmp_dir / f"fold{fold}_val.csv")
        test_csv  = str(tmp_dir / f"fold{fold}_test.csv")

        df.iloc[split["train_idx"]].to_csv(train_csv, index=False)
        df.iloc[split["val_idx"]].to_csv(val_csv,   index=False)
        df.iloc[split["test_idx"]].to_csv(test_csv,  index=False)

        # Patch config with fold-specific paths
        fold_cfg = _load_config(config_path)
        fold_cfg["paths"]["data_csv"]   = train_csv
        fold_cfg["paths"]["val_csv"]    = val_csv
        if "experiment" not in fold_cfg:
            fold_cfg["experiment"] = {}
        fold_cfg["experiment"]["run_name"] = f"kfold_{fold}"
        _save_config(fold_cfg, config_path)

        run_name = f"kfold_{fold}"

        # Train
        ok = _run([
            sys.executable, "train.py",
            "--run-name", run_name,
        ])
        if not ok:
            print(f"  Training failed for fold {fold}, skipping.")
            continue

        # Evaluate on held-out test fold
        _run([
            sys.executable, "evaluate.py",
            "--checkpoint", f"checkpoints/{run_name}_best.pt",
            "--output-name", f"kfold_{fold}",
            "--test-csv", test_csv,
        ])

        metrics_path = Path("results") / f"kfold_{fold}_metrics.json"
        if metrics_path.exists():
            with metrics_path.open(encoding="utf-8") as fh:
                fold_metrics.append(json.load(fh))

    # Restore original config
    _save_config(original_cfg, config_path)

    # Aggregate
    if fold_metrics:
        agg   = kfold.aggregate_fold_results(fold_metrics)
        table = kfold.format_results_table(agg)
        print("\n\nK-FOLD CROSS-VALIDATION RESULTS")
        print("="*55)
        print(table.to_string(index=False))
    else:
        print("No fold metrics collected — check training logs.")


if __name__ == "__main__":
    run_kfold()
