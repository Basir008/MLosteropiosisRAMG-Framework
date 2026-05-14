"""
kfold_trainer.py

Stratified 5-fold cross-validation framework for the combined dataset.

Stratification is performed on a compound key of (label, dataset_source)
so that every fold contains a proportionally representative sample from
each class *and* each contributing dataset.  This is the accepted
methodology for publishable multi-dataset experiments.

Usage
-----
>>> from data.kfold_trainer import KFoldCrossValidator
>>> kfold = KFoldCrossValidator("config.yaml", n_folds=5)
>>> splits = kfold.get_fold_splits(df)   # saves fold_splits.json
>>> agg = kfold.aggregate_fold_results(all_fold_metrics)
>>> table = kfold.format_results_table(agg)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold


_PAPER_METRICS: List[str] = [
    "auc_macro", "f1_macro", "kappa",
    "sensitivity_osteoporosis", "specificity_osteoporosis",
    "ppv_osteoporosis", "npv_osteoporosis",
    "mae", "rmse", "pearson_r", "spearman_r",
    "r2", "icc", "ece", "brier_score",
]


class KFoldCrossValidator:
    """
    Stratified K-fold cross-validation manager.

    Generates reproducible fold splits that are stratified by both
    label and dataset_source.  Results can be aggregated across
    folds to produce mean ± std with 95 % confidence intervals
    ready for inclusion in a paper table.

    Parameters
    ----------
    config_path : str   Path to ``config.yaml``.
    n_folds     : int   Number of folds (default 5).
    """

    def __init__(
        self,
        config_path: str = "config.yaml",
        n_folds:     int  = 5,
    ) -> None:
        with open(config_path, encoding="utf-8") as fh:
            self.config = yaml.safe_load(fh)
        self.n_folds    = n_folds
        self.results_dir = Path("results") / "kfold"
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Fold generation
    # ------------------------------------------------------------------

    def get_fold_splits(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Generate stratified fold splits and persist them as JSON.

        Stratification key: ``label + "_" + dataset_source``.  This
        ensures balanced class and dataset-source distributions across
        all folds.

        Within each fold, 15 % of the training set is held back as a
        validation set, leaving the held-out test fold intact.

        Parameters
        ----------
        df : pandas.DataFrame   Combined dataset (must have 'label'
                                and 'dataset_source' columns).

        Returns
        -------
        list of dicts with keys: fold, train_idx, val_idx, test_idx,
        train_size, val_size, test_size.
        """
        if "dataset_source" not in df.columns:
            df = df.copy()
            df["dataset_source"] = "unknown"

        strat_key = (
            df["label"].astype(str) + "_" + df["dataset_source"].astype(str)
        )

        skf = StratifiedKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=int(self.config.get("training", {}).get("seed", 42)),
        )

        splits: List[Dict[str, Any]] = []
        for fold_idx, (train_val_idx, test_idx) in enumerate(
            skf.split(df, strat_key), start=1
        ):
            # Carve out a validation split from the training pool
            val_size = max(1, int(len(train_val_idx) * 0.15))
            val_idx   = train_val_idx[:val_size]
            train_idx = train_val_idx[val_size:]

            split: Dict[str, Any] = {
                "fold":       fold_idx,
                "train_idx":  train_idx.tolist(),
                "val_idx":    val_idx.tolist(),
                "test_idx":   test_idx.tolist(),
                "train_size": len(train_idx),
                "val_size":   len(val_idx),
                "test_size":  len(test_idx),
            }
            splits.append(split)

            # Print label distribution for each split
            tr_dist  = df.iloc[train_idx]["label"].value_counts().sort_index().to_dict()
            val_dist = df.iloc[val_idx]["label"].value_counts().sort_index().to_dict()
            te_dist  = df.iloc[test_idx]["label"].value_counts().sort_index().to_dict()
            print(
                f"  Fold {fold_idx}: train={len(train_idx)} {tr_dist} | "
                f"val={len(val_idx)} {val_dist} | "
                f"test={len(test_idx)} {te_dist}"
            )

        # Persist splits for reproducibility
        split_path = self.results_dir / "fold_splits.json"
        with split_path.open("w", encoding="utf-8") as fh:
            json.dump(splits, fh, indent=2)
        print(f"\n  Fold splits saved → {split_path}")

        return splits

    # ------------------------------------------------------------------
    # Results aggregation
    # ------------------------------------------------------------------

    def aggregate_fold_results(
        self, fold_metrics: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """
        Aggregate per-fold metric dictionaries into mean ± std with 95 % CI.

        Parameters
        ----------
        fold_metrics : list of per-fold metric dicts

        Returns
        -------
        dict with keys ``<metric>_mean``, ``<metric>_std``,
        ``<metric>_95ci_lower``, ``<metric>_95ci_upper`` for each numeric
        metric that appears in at least one fold dict.
        """
        all_keys = {
            k for m in fold_metrics for k, v in m.items()
            if isinstance(v, (int, float))
        }
        aggregated: Dict[str, float] = {}

        for key in sorted(all_keys):
            values = [
                float(m[key]) for m in fold_metrics
                if isinstance(m.get(key), (int, float))
            ]
            if not values:
                continue
            n    = len(values)
            mean = float(np.mean(values))
            std  = float(np.std(values, ddof=1 if n > 1 else 0))
            sem  = std / np.sqrt(n) if n > 1 else 0.0

            aggregated[f"{key}_mean"]        = mean
            aggregated[f"{key}_std"]         = std
            aggregated[f"{key}_95ci_lower"]  = mean - 1.96 * sem
            aggregated[f"{key}_95ci_upper"]  = mean + 1.96 * sem

        # Save aggregated results
        agg_path = self.results_dir / "kfold_aggregated.json"
        with agg_path.open("w", encoding="utf-8") as fh:
            json.dump(aggregated, fh, indent=2)

        return aggregated

    # ------------------------------------------------------------------
    # Paper-ready table
    # ------------------------------------------------------------------

    def format_results_table(
        self, aggregated: Dict[str, float]
    ) -> pd.DataFrame:
        """
        Format aggregated K-fold results as a paper-ready table.

        Format: ``value ± std  [95% CI: lo – hi]``

        Parameters
        ----------
        aggregated : dict returned by :meth:`aggregate_fold_results`.

        Returns
        -------
        pandas.DataFrame saved as both CSV and LaTeX.
        """
        rows = []
        for metric in _PAPER_METRICS:
            mean = aggregated.get(f"{metric}_mean")
            std  = aggregated.get(f"{metric}_std")
            lo   = aggregated.get(f"{metric}_95ci_lower")
            hi   = aggregated.get(f"{metric}_95ci_upper")

            if mean is None:
                continue

            rows.append(
                {
                    "Metric":    metric.replace("_", " ").title(),
                    "Mean ± SD": f"{mean:.4f} ± {std:.4f}",
                    "95% CI":    f"[{lo:.4f}, {hi:.4f}]",
                }
            )

        df = pd.DataFrame(rows)

        csv_path   = self.results_dir / "kfold_summary.csv"
        latex_path = self.results_dir / "kfold_table.tex"

        df.to_csv(csv_path, index=False)
        try:
            df.to_latex(
                latex_path,
                index=False,
                caption=f"{self.n_folds}-Fold Stratified Cross-Validation Results",
                label="tab:kfold",
            )
        except Exception as exc:
            print(f"  LaTeX export failed: {exc}")

        print(f"\n  K-fold summary table → {csv_path}")
        return df
