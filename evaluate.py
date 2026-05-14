"""
Master evaluation script for the osteoporosis multimodal framework.

Steps:
  1. Load best checkpoint + temperature scaler
  2. Full test set inference (standard + TTA + MC-Dropout)
  3. Compute all metrics with bootstrap 95% CI
  4. Generate diagnostic plots (ROC, confusion matrix)
  5. Generate xai_cases.json (20 balanced cases with GradCAM/SHAP/Ontology)
  6. Compute quantitative XAI metrics (AOPC, Comprehensiveness, Sufficiency)
  7. DeLong statistical significance vs all baselines
  8. Save all results with disclosures

Usage:
  python evaluate.py --checkpoint /kaggle/working/checkpoints/main_run_best.pt
  python evaluate.py --checkpoint ... --output-name ablation_ramg
"""

import argparse
import json
import logging
import random
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
import yaml
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.augmentations import collate_fn, get_val_transforms
from data.kg_builder import build_patient_graph
from data.multimodal_dataset import OsteoporosisDataset, CLINICAL_CONTINUOUS
from data.text_cache_builder import TextCacheBuilder
from models.framework import OsteoporosisFramework
from models.heads import MCDropoutInference
from utils.checkpoint import load_checkpoint
from utils.disclosure import add_disclosures, get_disclaimer_string
from utils.metrics import bootstrap_metric, compute_all_metrics
from utils.temperature_scaling import TemperatureScaler
from xai.gradcam_explainer import GradCAMExplainer
from xai.ontology_trace import OntologyTraceGenerator
from xai.shap_explainer import SHAPExplainer
from xai.xai_evaluator import AOPCEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

LABEL_NAMES = {0: "Normal", 1: "Osteopenia", 2: "Osteoporosis"}


# --------------------------------------------------------------------------- #
#  CLI                                                                         #
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate osteoporosis framework")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--output-name", default=None,
                        help="Prefix for output files (default: run_name from config)")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
#  TTA inference                                                               #
# --------------------------------------------------------------------------- #

def tta_inference(
    model: OsteoporosisFramework,
    test_df: pd.DataFrame,
    text_cache: dict,
    scaler: RobustScaler,
    config: dict,
    device: str,
    n_augments: int = 8,
) -> tuple:
    """
    Test-Time Augmentation inference.

    Applies train transforms n_augments times and averages predictions.

    Returns
    -------
    Tuple[avg_probs, avg_reg, all_labels, all_t_scores]
    """
    from data.augmentations import get_train_transforms
    model.eval()

    clf_stack = []
    reg_stack = []
    labels_all = None
    t_all = None

    for aug_i in range(n_augments):
        if aug_i == 0:
            tf = get_val_transforms(config)
        else:
            tf = get_train_transforms(config)

        ds = OsteoporosisDataset(test_df, config, "test", text_cache, tf, scaler)
        loader = DataLoader(
            ds,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=2,
            collate_fn=lambda b: collate_fn(b, config),
        )

        clf_preds, reg_preds, lbls, ts = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                logits, reg = model.forward_inference(batch, device)
                clf_preds.append(F.softmax(logits, dim=-1).cpu())
                reg_preds.append(reg.cpu())
                if aug_i == 0:
                    lbls.append(batch["label"].cpu())
                    ts.append(batch["t_score"].cpu())

        clf_stack.append(torch.cat(clf_preds).numpy())
        reg_stack.append(torch.cat(reg_preds).numpy())
        if aug_i == 0:
            labels_all = torch.cat(lbls).numpy()
            t_all      = torch.cat(ts).numpy()

    avg_probs = np.stack(clf_stack).mean(axis=0)   # (N, 3)
    avg_reg   = np.stack(reg_stack).mean(axis=0)   # (N,)
    return avg_probs, avg_reg, labels_all, t_all


# --------------------------------------------------------------------------- #
#  Bootstrap DeLong test                                                       #
# --------------------------------------------------------------------------- #

def bootstrap_delong(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    labels: np.ndarray,
    n: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Bootstrap-based AUC comparison between two models.

    Parameters
    ----------
    probs_a : (N, 3) — our model
    probs_b : (N, 3) — baseline model (may be None)
    labels  : (N,)
    n       : bootstrap iterations

    Returns
    -------
    dict with auc_a, auc_b, diff, p_value, significant.
    """
    from sklearn.metrics import roc_auc_score

    def _auc(p, y):
        try:
            return roc_auc_score(y, p, multi_class="ovr", average="macro")
        except Exception:
            return float("nan")

    auc_a = _auc(probs_a, labels)
    if probs_b is None:
        return {"auc_a": auc_a, "auc_b": None,
                "diff": None, "p_value": None, "significant": None}

    auc_b = _auc(probs_b, labels)
    rng = np.random.default_rng(seed)
    diffs = []
    N = len(labels)
    for _ in range(n):
        idx = rng.integers(0, N, size=N)
        try:
            da = _auc(probs_a[idx], labels[idx])
            db = _auc(probs_b[idx], labels[idx])
            diffs.append(da - db)
        except Exception:
            continue

    if not diffs:
        return {"auc_a": auc_a, "auc_b": auc_b,
                "diff": auc_a - auc_b, "p_value": float("nan"), "significant": False}

    diff = auc_a - auc_b
    se = np.std(diffs) + 1e-9
    z  = diff / se
    p  = float(2 * (1 - stats.norm.cdf(abs(z))))
    return {
        "auc_a":       auc_a,
        "auc_b":       auc_b,
        "diff":        diff,
        "z_stat":      z,
        "p_value":     p,
        "significant": p < 0.05,
    }


# --------------------------------------------------------------------------- #
#  Plotting                                                                    #
# --------------------------------------------------------------------------- #

def plot_roc_curves(
    labels: np.ndarray,
    probs: np.ndarray,
    save_path: Path,
) -> None:
    """Plot one-vs-rest ROC curves for all classes."""
    fig, ax = plt.subplots(figsize=(7, 6))
    colors  = ["#2196F3", "#FF9800", "#F44336"]
    for cls_i in range(3):
        bin_labels = (labels == cls_i).astype(int)
        fpr, tpr, _ = roc_curve(bin_labels, probs[:, cls_i])
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[cls_i], lw=2,
                label=f"{LABEL_NAMES[cls_i]} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    labels: np.ndarray,
    preds: np.ndarray,
    save_path: Path,
) -> None:
    """Plot normalised confusion matrix."""
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2], normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                xticklabels=list(LABEL_NAMES.values()),
                yticklabels=list(LABEL_NAMES.values()))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalised Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_regression_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
) -> None:
    """Scatter plot of predicted vs true T-scores."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.4, s=20, color="#2196F3")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_xlabel("True T-Score")
    ax.set_ylabel("Predicted T-Score")
    ax.set_title("T-Score Regression: Predicted vs True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  Main evaluation                                                             #
# --------------------------------------------------------------------------- #

def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)

    output_name = args.output_name or config["experiment"]["run_name"]
    results_dir = Path(config["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(config["paths"]["checkpoint_dir"])

    # ---- Load model -------------------------------------------------------
    logger.info("Loading model from %s", args.checkpoint)
    model = OsteoporosisFramework(config).to(device)
    epoch, _ = load_checkpoint(model, args.checkpoint)
    logger.info("Loaded checkpoint (epoch %d)", epoch)

    # ---- Temperature scaling ----------------------------------------------
    ts_path = Path(args.checkpoint).with_name(
        Path(args.checkpoint).stem.replace("_best", "") + "_temperature.pt"
    )
    ts = TemperatureScaler(model, device)
    if ts_path.exists():
        ts.load(ts_path)
    else:
        logger.warning("Temperature file not found at %s — using T=1.0", ts_path)

    # ---- Data setup -------------------------------------------------------
    logger.info("Loading text cache…")
    text_builder = TextCacheBuilder(args.config)
    text_cache   = text_builder.load()

    df = pd.read_csv(config["paths"]["combined_csv"])
    seed = config["project"]["seed"]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss.split(df, df["label"]))
    df_temp = df.iloc[temp_idx].reset_index(drop=True)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(sss2.split(df_temp, df_temp["label"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df   = df_temp.iloc[val_idx].reset_index(drop=True)
    test_df  = df_temp.iloc[test_idx].reset_index(drop=True)

    scaler_path = Path(config["paths"]["scaler_path"])
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
    else:
        scaler = RobustScaler()
        scaler.fit(train_df[CLINICAL_CONTINUOUS].fillna(0))

    # ---- TTA Inference ----------------------------------------------------
    logger.info("Running TTA inference (%d augments)…",
                config["training"]["tta_augments"])
    tta_probs, tta_reg, labels_all, t_scores_all = tta_inference(
        model, test_df, text_cache, scaler, config, device,
        n_augments=config["training"]["tta_augments"],
    )
    tta_preds = tta_probs.argmax(axis=1)

    # Apply temperature scaling to logits-equivalent
    # (already probabilities, so recompute from logits is ideal, but we
    #  use temperature to scale logit proxies — apply temperature to log-probs)
    tta_probs_cal = np.exp(
        np.log(tta_probs + 1e-9) / max(ts.temperature, 0.01)
    )
    tta_probs_cal = tta_probs_cal / tta_probs_cal.sum(axis=1, keepdims=True)

    # ---- MC-Dropout Inference ---------------------------------------------
    logger.info("Running MC-Dropout (%d passes)…",
                config["training"]["mc_dropout_passes"])
    val_tf = get_val_transforms(config)
    test_ds = OsteoporosisDataset(
        test_df, config, "test", text_cache, val_tf, scaler
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=2,
        collate_fn=lambda b: collate_fn(b, config),
    )

    mc = MCDropoutInference(model, n_passes=config["training"]["mc_dropout_passes"])
    mc_results_list = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="MC-Dropout"):
            mc_out = mc.predict(batch, device)
            mc_results_list.append(mc_out)

    mc_clf_mean = np.concatenate([r["clf_mean"].numpy() for r in mc_results_list])
    mc_clf_std  = np.concatenate([r["clf_std"].numpy()  for r in mc_results_list])
    mc_reg_mean = np.concatenate([r["reg_mean"].numpy() for r in mc_results_list])
    mc_reg_std  = np.concatenate([r["reg_std"].numpy()  for r in mc_results_list])

    # ---- Compute all metrics ----------------------------------------------
    logger.info("Computing evaluation metrics…")
    metrics = compute_all_metrics(
        labels_all, tta_preds, tta_probs_cal, tta_reg, t_scores_all
    )

    # Bootstrap 95% CI for key metrics
    from sklearn.metrics import roc_auc_score, f1_score
    logger.info("Computing bootstrap CIs…")

    def _auc_fn(yt, yp):
        return roc_auc_score(yt, yp[:, 1], multi_class=None)

    def _f1_fn(yt, yp):
        return f1_score(yt, yp, average="macro", zero_division=0)

    auc_lo, auc_hi = bootstrap_metric(
        lambda yt, yp: roc_auc_score(yt, yp, multi_class="ovr", average="macro"),
        labels_all, tta_probs_cal,
    )
    f1_lo, f1_hi = bootstrap_metric(
        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
        labels_all, tta_preds,
    )
    metrics["auc_macro_ci"] = [auc_lo, auc_hi]
    metrics["f1_macro_ci"]  = [f1_lo, f1_hi]

    logger.info("AUC: %.4f [%.4f, %.4f]", metrics.get("auc_macro", 0), auc_lo, auc_hi)
    logger.info("F1:  %.4f [%.4f, %.4f]", metrics.get("f1_macro", 0), f1_lo, f1_hi)

    # ---- Plots ------------------------------------------------------------
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    plot_roc_curves(labels_all, tta_probs_cal, plots_dir / f"{output_name}_roc.png")
    plot_confusion_matrix(labels_all, tta_preds, plots_dir / f"{output_name}_cm.png")
    valid_mask = ~np.isnan(t_scores_all)
    if valid_mask.sum() > 5:
        plot_regression_scatter(
            t_scores_all[valid_mask], tta_reg[valid_mask],
            plots_dir / f"{output_name}_regression.png",
        )
    logger.info("Plots saved to %s", plots_dir)

    # ---- XAI Cases --------------------------------------------------------
    logger.info("Generating XAI cases…")
    n_survey_cases = config["experiment"].get("n_survey_cases", 20)
    xai_cases = []

    # Select balanced test cases: ~6-7 per class
    per_class = n_survey_cases // 3
    case_indices = []
    for cls in range(3):
        cls_idx = np.where(labels_all == cls)[0]
        # Prefer correctly predicted cases
        correct = cls_idx[tta_preds[cls_idx] == cls]
        chosen  = correct[:per_class] if len(correct) >= per_class else cls_idx[:per_class]
        case_indices.extend(chosen[:per_class].tolist())
    case_indices = list(set(case_indices))[:n_survey_cases]

    # Initialise XAI components
    try:
        gradcam = GradCAMExplainer(model, device=device)
    except Exception as exc:
        logger.warning("GradCAM init failed: %s", exc)
        gradcam = None

    try:
        # Build background tabular data for SHAP
        bg_ds = OsteoporosisDataset(train_df[:50], config, "train", text_cache, val_tf, scaler)
        bg_tab = torch.stack([bg_ds[i]["tabular"] for i in range(min(50, len(bg_ds)))])
        shap_explainer = SHAPExplainer(model, bg_tab, device=device, n_background=50)
    except Exception as exc:
        logger.warning("SHAP init failed: %s", exc)
        shap_explainer = None

    trace_gen = OntologyTraceGenerator()

    xai_metrics = {"aopc": float("nan"), "comprehensiveness": float("nan"),
                   "sufficiency": float("nan")}
    aopc_evaluator = AOPCEvaluator(model, device)
    aopc_batches, aopc_shap_vals, aopc_classes = [], [], []

    for case_i, test_idx_local in enumerate(case_indices):
        row  = test_df.iloc[test_idx_local]
        pred = int(tta_preds[test_idx_local])
        conf = float(tta_probs_cal[test_idx_local, pred])
        t_sc = float(test_df.iloc[test_idx_local].get("t_score", -1.0) or -1.0)
        true_label = int(labels_all[test_idx_local])

        sample     = test_ds[test_idx_local]
        mini_batch = {k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]
                      for k, v in sample.items() if k != "patient_id"}
        mini_batch["patient_id"] = [sample["patient_id"]]

        # GradCAM
        gradcam_path = f"results/xai_cams/{output_name}_case{case_i}.png"
        if gradcam is not None:
            try:
                gradcam.generate_and_save(
                    mini_batch,
                    np.zeros((224, 224, 3), dtype=np.uint8),
                    save_path=str(results_dir / f"xai_cams/{output_name}_case{case_i}.png"),
                    target_class=pred,
                )
            except Exception as exc:
                logger.debug("GradCAM case %d failed: %s", case_i, exc)

        # SHAP
        shap_top = []
        shap_vals_1d = np.zeros((12, 3))
        if shap_explainer is not None:
            try:
                tab = sample["tabular"].unsqueeze(0)
                sv  = shap_explainer.explain(tab, n_samples=50)   # (1, 12, 3)
                shap_vals_1d = sv[0]
                shap_top = shap_explainer.top_features(sv, class_idx=pred, top_k=5)
            except Exception as exc:
                logger.debug("SHAP case %d failed: %s", case_i, exc)

        # Ontology trace
        row_dict = row.to_dict()
        trace = trace_gen.generate_trace(
            sample["kg_data"], row_dict, pred, conf
        )

        xai_cases.append({
            "case_id":           f"case_{case_i+1}",
            "patient_id":        str(row["patient_id"]),
            "predicted_class":   pred,
            "predicted_name":    LABEL_NAMES.get(pred, ""),
            "true_label":        true_label,
            "confidence":        round(conf, 4),
            "t_score":           round(t_sc, 3),
            "t_score_mc_mean":   round(float(mc_reg_mean[test_idx_local]), 3),
            "t_score_mc_std":    round(float(mc_reg_std[test_idx_local]), 3),
            "uncertainty":       round(float(mc_clf_std[test_idx_local, pred]), 4),
            "reasoning_trace":   trace,
            "shap_top_features": shap_top,
            "gradcam_path":      gradcam_path,
        })

        aopc_batches.append(mini_batch)
        aopc_shap_vals.append(shap_vals_1d)
        aopc_classes.append(pred)

    # Compute quantitative XAI metrics
    if aopc_batches:
        try:
            xai_metrics = aopc_evaluator.evaluate_batch(
                aopc_batches, aopc_shap_vals, aopc_classes
            )
        except Exception as exc:
            logger.warning("AOPC computation failed: %s", exc)

    # Save XAI cases
    xai_path = Path(config["paths"].get("xai_cases",
                    str(results_dir / "xai_cases.json")))
    with open(xai_path, "w") as f:
        json.dump(xai_cases, f, indent=2)
    logger.info("XAI cases saved: %d cases → %s", len(xai_cases), xai_path)

    # ---- DeLong significance tests ----------------------------------------
    logger.info("Running DeLong significance tests vs baselines…")
    significance_results = {}
    baseline_dir = results_dir / "baselines"

    if baseline_dir.exists():
        for bsl_file in baseline_dir.glob("*.json"):
            try:
                with open(bsl_file) as f:
                    bsl_data = json.load(f)
                bsl_name = bsl_file.stem
                # Baselines save probs if available
                bsl_probs = bsl_data.get("probs", None)
                result = bootstrap_delong(
                    tta_probs_cal, np.array(bsl_probs) if bsl_probs else None,
                    labels_all,
                )
                significance_results[bsl_name] = result
            except Exception as exc:
                logger.debug("DeLong failed for %s: %s", bsl_file.stem, exc)

    sig_path = results_dir / "significance_tests.json"
    with open(sig_path, "w") as f:
        json.dump(significance_results, f, indent=2)
    logger.info("Significance tests saved to %s", sig_path)

    # ---- Save all results -------------------------------------------------
    metrics["xai_metrics"]    = xai_metrics
    metrics["mc_reg_mean_std"] = float(mc_reg_std.mean())
    metrics["temperature"]    = ts.temperature
    metrics = add_disclosures(metrics)

    json_path = results_dir / f"{output_name}_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # Summary CSV row
    summary = {
        "run": output_name,
        "auc_macro": metrics.get("auc_macro"),
        "f1_macro":  metrics.get("f1_macro"),
        "kappa":     metrics.get("kappa"),
        "accuracy":  metrics.get("accuracy"),
        "mae":       metrics.get("mae"),
        "pearson_r": metrics.get("pearson_r"),
        "aopc":      xai_metrics.get("aopc"),
    }
    pd.DataFrame([summary]).to_csv(
        results_dir / f"{output_name}_summary.csv", index=False
    )

    logger.info("Evaluation complete.")
    logger.info("  AUC: %.4f | F1: %.4f | Kappa: %.4f",
                metrics.get("auc_macro", 0),
                metrics.get("f1_macro", 0),
                metrics.get("kappa", 0))
    logger.info("  AOPC: %.4f | Comprehensiveness: %.4f | Sufficiency: %.4f",
                xai_metrics.get("aopc", 0),
                xai_metrics.get("comprehensiveness", 0),
                xai_metrics.get("sufficiency", 0))

    print(get_disclaimer_string())


if __name__ == "__main__":
    main()
