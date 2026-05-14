"""
RAMG ablation study orchestrator.

Runs train.py + evaluate.py for each text modality configuration
and aggregates results into a comparison table.

Text modes evaluated:
  ramg     — BM25-retrieved MTSamples notes (full system)
  template — rule-based clinical narrative generation
  random   — randomly sampled notes (no conditioning)
  none     — empty string (no text modality)
"""

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

ABLATION_MODES = ["ramg", "template", "random", "none"]

KEY_METRICS = [
    "auc_macro", "f1_macro", "f1_weighted",
    "kappa", "accuracy", "sensitivity_class2",
    "specificity_class2", "mae", "pearson_r",
]


class AblationRunner:
    """
    Orchestrates the RAMG text modality ablation study.

    For each text mode, trains a model for ablation_epochs and
    evaluates on the held-out test set.
    """

    def __init__(self, config_path: str) -> None:
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.config_path = config_path
        self.results_dir = Path(self.config["paths"]["results_dir"]) / "ablation"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = Path(self.config["paths"]["checkpoint_dir"])

    def _run_subprocess(self, cmd: List[str]) -> int:
        """Run a subprocess command and stream output."""
        logger.info("Running: %s", " ".join(cmd))
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            print(line, end="")
        proc.wait()
        return proc.returncode

    def run_mode(self, text_mode: str) -> Optional[Dict]:
        """
        Train and evaluate for a single text mode.

        Parameters
        ----------
        text_mode : str
            One of: 'ramg', 'template', 'random', 'none'.

        Returns
        -------
        dict of metrics or None on failure.
        """
        run_name = f"ablation_{text_mode}"
        ckpt_path = self.checkpoint_dir / f"{run_name}_best.pt"
        epochs = self.config["training"]["ablation_epochs"]
        patience = self.config["training"]["ablation_patience"]

        logger.info("=" * 60)
        logger.info("Ablation mode: %s (epochs=%d, patience=%d)",
                    text_mode, epochs, patience)
        logger.info("=" * 60)

        # Train
        train_cmd = [
            sys.executable, "train.py",
            "--config", self.config_path,
            "--text-mode", text_mode,
            "--run-name", run_name,
            "--epochs", str(epochs),
            "--patience", str(patience),
        ]
        rc = self._run_subprocess(train_cmd)
        if rc != 0:
            logger.error("train.py failed for mode=%s (return code %d)", text_mode, rc)
            return None

        if not ckpt_path.exists():
            logger.error("Checkpoint not found for mode=%s: %s", text_mode, ckpt_path)
            return None

        # Evaluate
        eval_cmd = [
            sys.executable, "evaluate.py",
            "--config", self.config_path,
            "--checkpoint", str(ckpt_path),
            "--output-name", run_name,
        ]
        rc = self._run_subprocess(eval_cmd)
        if rc != 0:
            logger.warning("evaluate.py failed for mode=%s", text_mode)

        # Load saved metrics
        metrics_path = Path(self.config["paths"]["results_dir"]) / f"{run_name}_metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
            metrics["text_mode"] = text_mode
            return metrics

        logger.warning("Metrics file not found: %s", metrics_path)
        return {"text_mode": text_mode}

    def run_all(self, modes: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Run ablation for all text modes and save comparison tables.

        Parameters
        ----------
        modes : List[str], optional
            Subset of ABLATION_MODES to run. Defaults to all.

        Returns
        -------
        pd.DataFrame — one row per mode.
        """
        modes = modes or ABLATION_MODES
        all_results: List[Dict] = []

        for mode in modes:
            metrics = self.run_mode(mode)
            if metrics:
                all_results.append(metrics)
            else:
                all_results.append({"text_mode": mode})

        if not all_results:
            logger.error("No ablation results collected.")
            return pd.DataFrame()

        df = pd.DataFrame(all_results)

        # Save CSV
        csv_path = self.results_dir / "ablation_comparison.csv"
        df.to_csv(csv_path, index=False)
        logger.info("Ablation CSV saved to %s", csv_path)

        # Save LaTeX
        display_cols = ["text_mode"] + [c for c in KEY_METRICS if c in df.columns]
        tex_df = df[display_cols].copy()
        tex_df.columns = (
            ["Text Mode"] +
            ["AUC", "F1 (macro)", "F1 (wtd)", "Kappa",
             "Accuracy", "Sens. (Osteo.)", "Spec. (Osteo.)",
             "MAE", "Pearson r"][:len(display_cols) - 1]
        )
        tex_path = self.results_dir / "ablation_table.tex"
        tex_df.to_latex(
            tex_path, index=False, float_format="%.4f",
            caption="RAMG text modality ablation study results.",
            label="tab:ablation",
        )
        logger.info("Ablation LaTeX table saved to %s", tex_path)

        # Print summary
        print("\n=== RAMG Ablation Results ===")
        print(df[display_cols].to_string(index=False))
        return df


# --------------------------------------------------------------------------- #
#  CLI entry point                                                             #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAMG ablation study runner")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--modes", nargs="+", default=None, choices=ABLATION_MODES,
        help="Text modes to ablate. Defaults to all 4.",
    )
    args = parser.parse_args()

    runner = AblationRunner(args.config)
    runner.run_all(modes=args.modes)
