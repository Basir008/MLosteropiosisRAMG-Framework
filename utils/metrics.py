"""
Comprehensive evaluation metrics for the osteoporosis multimodal framework.

Includes classification metrics (AUC, F1, Kappa, Sensitivity, Specificity,
PPV, NPV, ECE, Brier), regression metrics (MAE, RMSE, Pearson/Spearman r,
R², ICC), and bootstrap confidence interval estimation.
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Classification metrics                                                      #
# --------------------------------------------------------------------------- #

def _per_class_sensitivity_specificity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = 3,
) -> Tuple[List[float], List[float]]:
    """Compute per-class sensitivity (recall) and specificity."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    sensitivity = []
    specificity = []
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens = tp / (tp + fn + 1e-8)
        spec = tn / (tn + fp + 1e-8)
        sensitivity.append(float(sens))
        specificity.append(float(spec))
    return sensitivity, specificity


def _per_class_ppv_npv(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = 3,
) -> Tuple[List[float], List[float]]:
    """Compute per-class PPV (precision) and NPV."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    ppv_list = []
    npv_list = []
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fn - fp
        ppv = tp / (tp + fp + 1e-8)
        npv = tn / (tn + fn + 1e-8)
        ppv_list.append(float(ppv))
        npv_list.append(float(npv))
    return ppv_list, npv_list


def _expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE)."""
    y_pred_cls = y_prob.argmax(axis=1)
    confidence = y_prob.max(axis=1)
    correct = (y_pred_cls == y_true).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidence >= bin_edges[i]) & (confidence < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc  = correct[mask].mean()
        bin_conf = confidence[mask].mean()
        ece += (mask.sum() / len(y_true)) * abs(bin_acc - bin_conf)
    return float(ece)


# --------------------------------------------------------------------------- #
#  Regression metrics                                                          #
# --------------------------------------------------------------------------- #

def _icc(y_reg: np.ndarray, y_true: np.ndarray) -> float:
    """Compute ICC(2,1) — two-way mixed, absolute agreement."""
    try:
        import pingouin as pg
        import pandas as pd
        df = pd.DataFrame({
            "rater1": y_reg.flatten(),
            "rater2": y_true.flatten(),
            "subj":   np.arange(len(y_reg)),
        })
        df_long = pd.melt(df, id_vars="subj",
                          value_vars=["rater1", "rater2"],
                          var_name="rater", value_name="score")
        icc_df = pg.intraclass_corr(
            data=df_long, targets="subj", raters="rater", ratings="score"
        )
        icc_val = icc_df[icc_df["Type"] == "ICC2"]["ICC"].values
        return float(icc_val[0]) if len(icc_val) > 0 else float("nan")
    except Exception:
        return float("nan")


# --------------------------------------------------------------------------- #
#  Main metric computation                                                     #
# --------------------------------------------------------------------------- #

def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    y_reg: np.ndarray,
    y_t_score: np.ndarray,
) -> Dict[str, float]:
    """
    Compute the full suite of classification and regression metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth class labels (N,).
    y_pred : np.ndarray
        Predicted class labels (N,).
    y_prob : np.ndarray
        Predicted class probabilities (N, 3).
    y_reg : np.ndarray
        Predicted T-scores (N,).
    y_t_score : np.ndarray
        True T-scores (N,).

    Returns
    -------
    Dict[str, float]
    """
    metrics: Dict[str, float] = {}
    n_classes = 3

    # ---- Classification ---------------------------------------------------
    try:
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    except Exception:
        metrics["accuracy"] = float("nan")

    try:
        metrics["f1_macro"]    = float(f1_score(y_true, y_pred, average="macro",    zero_division=0))
        metrics["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        f1_per = f1_score(y_true, y_pred, average=None, zero_division=0)
        for i, v in enumerate(f1_per):
            metrics[f"f1_class{i}"] = float(v)
    except Exception:
        metrics["f1_macro"] = float("nan")

    try:
        metrics["kappa"] = float(
            cohen_kappa_score(y_true, y_pred, weights="quadratic")
        )
    except Exception:
        metrics["kappa"] = float("nan")

    # AUC (one-vs-rest)
    try:
        if y_prob.shape[1] == n_classes:
            metrics["auc_macro"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
            for i in range(n_classes):
                binary = (y_true == i).astype(int)
                try:
                    metrics[f"auc_class{i}"] = float(
                        roc_auc_score(binary, y_prob[:, i])
                    )
                except Exception:
                    metrics[f"auc_class{i}"] = float("nan")
    except Exception:
        metrics["auc_macro"] = float("nan")

    # Sensitivity, Specificity, PPV, NPV
    try:
        sensitivity, specificity = _per_class_sensitivity_specificity(
            y_true, y_pred, n_classes
        )
        ppv_list, npv_list = _per_class_ppv_npv(y_true, y_pred, n_classes)
        for i in range(n_classes):
            metrics[f"sensitivity_class{i}"] = sensitivity[i]
            metrics[f"specificity_class{i}"] = specificity[i]
            metrics[f"ppv_class{i}"]         = ppv_list[i]
            metrics[f"npv_class{i}"]         = npv_list[i]
    except Exception:
        pass

    # ECE and Brier
    try:
        metrics["ece"] = _expected_calibration_error(y_true, y_prob)
    except Exception:
        metrics["ece"] = float("nan")

    try:
        # Macro Brier: average over one-vs-rest binary scores
        brier_scores = []
        for i in range(n_classes):
            binary = (y_true == i).astype(float)
            brier_scores.append(brier_score_loss(binary, y_prob[:, i]))
        metrics["brier_score"] = float(np.mean(brier_scores))
    except Exception:
        metrics["brier_score"] = float("nan")

    # ---- Regression -------------------------------------------------------
    valid = ~(np.isnan(y_t_score) | np.isnan(y_reg))
    if valid.sum() > 1:
        yt = y_t_score[valid]
        yr = y_reg[valid]
        try:
            metrics["mae"]  = float(np.mean(np.abs(yr - yt)))
            metrics["rmse"] = float(np.sqrt(np.mean((yr - yt) ** 2)))
        except Exception:
            metrics["mae"] = metrics["rmse"] = float("nan")

        try:
            r, p = stats.pearsonr(yr, yt)
            metrics["pearson_r"] = float(r)
            metrics["pearson_p"] = float(p)
        except Exception:
            metrics["pearson_r"] = float("nan")

        try:
            rho, p2 = stats.spearmanr(yr, yt)
            metrics["spearman_r"] = float(rho)
        except Exception:
            metrics["spearman_r"] = float("nan")

        try:
            ss_res = ((yt - yr) ** 2).sum()
            ss_tot = ((yt - yt.mean()) ** 2).sum()
            metrics["r_squared"] = float(1 - ss_res / (ss_tot + 1e-8))
        except Exception:
            metrics["r_squared"] = float("nan")

        try:
            metrics["icc"] = _icc(yr, yt)
        except Exception:
            metrics["icc"] = float("nan")
    else:
        for k in ["mae", "rmse", "pearson_r", "spearman_r", "r_squared", "icc"]:
            metrics[k] = float("nan")

    return metrics


# --------------------------------------------------------------------------- #
#  Bootstrap confidence intervals                                              #
# --------------------------------------------------------------------------- #

def bootstrap_metric(
    metric_fn: Callable,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Compute bootstrap confidence interval for a scalar metric.

    Parameters
    ----------
    metric_fn : Callable
        Function(y_true, y_pred) → float.
    y_true : np.ndarray
    y_pred : np.ndarray
    n : int
        Number of bootstrap iterations.
    ci : float
        Confidence level (e.g. 0.95 for 95%).
    seed : int

    Returns
    -------
    Tuple[lower, upper]
    """
    rng = np.random.default_rng(seed)
    N = len(y_true)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, N, size=N)
        try:
            s = metric_fn(y_true[idx], y_pred[idx])
            scores.append(float(s))
        except Exception:
            continue

    if not scores:
        return float("nan"), float("nan")

    alpha = 1.0 - ci
    lower = float(np.percentile(scores, 100 * alpha / 2))
    upper = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return lower, upper
