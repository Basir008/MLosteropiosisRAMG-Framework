"""
demo_graphs.py — Generates ALL research-grade visualisation graphs
from synthetic dummy data. No GPU, no Kaggle dataset required.

Run:
    python demo_graphs.py

Output directory: outputs/graphs/
"""

import argparse
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

CLASS_NAMES  = ["Normal", "Osteopenia", "Osteoporosis"]
FEATURE_NAMES = [
    "Age", "Menopause Age", "BMI", "Calcium Intake",
    "Vitamin D", "Prior T-Score",
    "Gender", "Diabetes", "Thyroidism",
    "Fracture History", "Smoking", "Alcohol",
]
MODALITIES   = ["Vision Only", "Tabular Only", "Vision+Tab", "Vision+Tab+KG", "Full (Ours)"]
TEXT_MODES   = ["ramg", "template", "random", "none"]

SEED = 42
np.random.seed(SEED)

OUT_DIR = Path("outputs") / "graphs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
PALETTE = ["#4C72B0", "#DD8452", "#55A868"]   # blue, orange, green

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, name: str) -> None:
    p = OUT_DIR / name
    fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved → %s", p)


def _synthetic_probs(n: int = 300, noise: float = 0.25) -> tuple:
    """Generate synthetic labels and class probabilities."""
    labels = np.random.choice([0, 1, 2], size=n, p=[0.30, 0.40, 0.30])
    probs  = np.zeros((n, 3), dtype=np.float32)
    for i, y in enumerate(labels):
        row = np.random.dirichlet([0.1, 0.1, 0.1])
        row[y] += 2.0 - noise * np.random.rand()
        row /= row.sum()
        probs[i] = row
    preds = probs.argmax(axis=1)
    return labels, probs, preds


def _roc_ovr(labels: np.ndarray, probs: np.ndarray):
    """Compute one-vs-rest ROC curves."""
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    binarised = label_binarize(labels, classes=[0, 1, 2])
    curves = {}
    for c in range(3):
        fpr, tpr, _ = roc_curve(binarised[:, c], probs[:, c])
        curves[c] = (fpr, tpr, auc(fpr, tpr))
    return curves


# ─────────────────────────────────────────────────────────────────────────────
# 1. ROC Curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curves() -> None:
    """Multi-class one-vs-rest ROC with AUC annotations."""
    labels, probs, _ = _synthetic_probs(400)
    curves = _roc_ovr(labels, probs)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    linestyles = ["-", "--", "-."]
    for c, ls in zip(range(3), linestyles):
        fpr, tpr, roc_auc = curves[c]
        ax.plot(fpr, tpr, color=PALETTE[c], lw=2, ls=ls,
                label=f"{CLASS_NAMES[c]}  AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — One-vs-Rest (OvR)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    _save(fig, "01_roc_curves.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix() -> None:
    """Normalised confusion matrix with raw counts in cells."""
    from sklearn.metrics import confusion_matrix
    labels, _, preds = _synthetic_probs(400)
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm_norm, annot=False, fmt=".2f",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        cmap="Blues", linewidths=0.5, linecolor="white",
        vmin=0, vmax=1, ax=ax,
    )
    # Overlay raw count + normalised fraction
    for i in range(3):
        for j in range(3):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j + 0.5, i + 0.5,
                    f"{cm_norm[i,j]:.2f}\n(n={cm[i,j]})",
                    ha="center", va="center", fontsize=9, color=color)
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title("Confusion Matrix (Normalised)", fontweight="bold")
    _save(fig, "02_confusion_matrix.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Regression Scatter — T-Score
# ─────────────────────────────────────────────────────────────────────────────

def plot_regression_scatter() -> None:
    """Predicted vs actual T-score with identity line and 95 % CI band."""
    n = 300
    actual   = np.random.uniform(-3.5, 0.5, n)
    noise    = np.random.normal(0, 0.35, n)
    predicted = actual + noise

    slope, intercept, r, p, se = stats.linregress(actual, predicted)
    x_line = np.linspace(actual.min(), actual.max(), 100)
    y_line = slope * x_line + intercept

    # Bootstrap CI on predictions
    boot_preds = [
        (slope + np.random.normal(0, se)) * x_line + intercept
        for _ in range(500)
    ]
    ci_low  = np.percentile(boot_preds, 2.5, axis=0)
    ci_high = np.percentile(boot_preds, 97.5, axis=0)

    mae  = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(actual, predicted, alpha=0.45, s=22, color=PALETTE[0],
               edgecolors="none", label="Patient")
    ax.plot(x_line, x_line, "k--", lw=1.2, label="Identity line")
    ax.plot(x_line, y_line, color=PALETTE[1], lw=2,
            label=f"Fit  r={r:.3f}")
    ax.fill_between(x_line, ci_low, ci_high, alpha=0.15, color=PALETTE[1])
    ax.set_xlabel("Actual T-Score", fontweight="bold")
    ax.set_ylabel("Predicted T-Score", fontweight="bold")
    ax.set_title(
        f"T-Score Regression  |  MAE={mae:.3f}  RMSE={rmse:.3f}",
        fontweight="bold",
    )
    ax.legend(fontsize=9)
    _save(fig, "03_regression_scatter.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. SHAP Feature Importance
# ─────────────────────────────────────────────────────────────────────────────

def plot_shap_importance() -> None:
    """SHAP mean |value| bar chart (one panel per class)."""
    n_features = len(FEATURE_NAMES)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for c, (ax, cname, col) in enumerate(zip(axes, CLASS_NAMES, PALETTE)):
        shap_vals = np.abs(np.random.exponential(0.5, n_features))
        shap_vals /= shap_vals.sum()
        order = np.argsort(shap_vals)
        ax.barh(
            [FEATURE_NAMES[i] for i in order],
            shap_vals[order],
            color=col, alpha=0.85,
        )
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(f"Class: {cname}", fontweight="bold")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("SHAP Feature Importance by Class", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "04_shap_importance.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. GradCAM Saliency Map
# ─────────────────────────────────────────────────────────────────────────────

def plot_gradcam_overlay() -> None:
    """Synthetic GradCAM heatmap overlaid on a dummy X-ray image."""
    import matplotlib.cm as cm

    H = W = 224

    # Fake X-ray: dark background, bright bone structure
    rng = np.random.default_rng(SEED)
    xray = rng.normal(0.35, 0.08, (H, W)).clip(0, 1).astype(np.float32)
    # Add a bright elliptical "bone" region
    yy, xx = np.mgrid[0:H, 0:W]
    bone_mask = ((xx - W // 2) ** 2 / (W * 0.25) ** 2
                 + (yy - H // 2) ** 2 / (H * 0.35) ** 2) < 1
    xray[bone_mask] += rng.uniform(0.25, 0.45, bone_mask.sum())
    xray = xray.clip(0, 1)

    # Synthetic GradCAM: Gaussian activation centred on "bone"
    from scipy.ndimage import gaussian_filter
    r_start, r_end = H // 3, (2 * H) // 3
    c_start, c_end = W // 4, (3 * W) // 4
    cam = np.zeros((H, W), dtype=np.float32)
    cam[r_start:r_end, c_start:c_end] = rng.uniform(
        0.4, 1.0, (r_end - r_start, c_end - c_start)
    )
    cam = gaussian_filter(cam, sigma=18)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # Blend
    heatmap_rgb = matplotlib.colormaps["jet"](cam)[:, :, :3]
    xray_rgb    = np.stack([xray] * 3, axis=-1)
    overlay     = (0.55 * xray_rgb + 0.45 * heatmap_rgb).clip(0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].imshow(xray, cmap="gray"); axes[0].set_title("Original X-ray")
    axes[1].imshow(cam,  cmap="jet");  axes[1].set_title("GradCAM Map")
    axes[2].imshow(overlay);           axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("GradCAM Saliency — Predicted: Osteoporosis (Class 2)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, "05_gradcam_overlay.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Calibration Curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_calibration_curve() -> None:
    """Reliability diagram before and after temperature scaling."""
    from sklearn.calibration import calibration_curve
    from sklearn.preprocessing import label_binarize

    labels, probs, _ = _synthetic_probs(500, noise=0.45)
    binarised = label_binarize(labels, classes=[0, 1, 2])

    # Simulate calibrated probs (slightly better)
    probs_cal = (probs ** 0.85)
    probs_cal /= probs_cal.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for c, ax in enumerate(axes):
        for prob_set, label, ls in [
            (probs,     "Before calibration", "--"),
            (probs_cal, "After T-scaling",    "-"),
        ]:
            fraction, mean_pred = calibration_curve(
                binarised[:, c], prob_set[:, c],
                n_bins=8, strategy="uniform",
            )
            ax.plot(mean_pred, fraction, marker="o", ms=5, lw=2,
                    label=label, linestyle=ls)
        ax.plot([0, 1], [0, 1], "k:", lw=1, label="Perfect")
        ax.set_title(f"{CLASS_NAMES[c]}", fontweight="bold")
        ax.set_xlabel("Mean Predicted Prob.")
        if c == 0:
            ax.set_ylabel("Fraction of Positives")
        ax.legend(fontsize=8)
    fig.suptitle("Calibration Curves (Reliability Diagrams)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "06_calibration_curves.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Training Loss & Metric Curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves() -> None:
    """Loss and F1-macro across epochs with SWA + early-stop markers."""
    epochs = 50
    t = np.arange(1, epochs + 1)

    train_loss = 1.6 * np.exp(-0.08 * t) + 0.25 + np.random.normal(0, 0.012, epochs)
    val_loss   = 1.5 * np.exp(-0.07 * t) + 0.32 + np.random.normal(0, 0.018, epochs)
    val_f1     = 0.68 * (1 - np.exp(-0.12 * t)) + np.random.normal(0, 0.008, epochs)
    val_f1     = np.clip(val_f1, 0, 1)

    best_ep    = int(val_f1.argmax()) + 1
    swa_start  = 38

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    # Loss
    ax1.plot(t, train_loss, label="Train Loss", color=PALETTE[0], lw=2)
    ax1.plot(t, val_loss,   label="Val Loss",   color=PALETTE[1], lw=2, ls="--")
    ax1.axvline(swa_start, color="purple", ls=":", lw=1.5, label=f"SWA start (ep {swa_start})")
    ax1.axvline(best_ep,   color="green",  ls=":", lw=1.5, label=f"Best ckpt (ep {best_ep})")
    ax1.set_ylabel("Combined Loss")
    ax1.legend(fontsize=9)
    ax1.set_title("Training Dynamics", fontweight="bold")

    # F1
    ax2.plot(t, val_f1, label="Val Macro-F1", color=PALETTE[2], lw=2)
    ax2.axvline(swa_start, color="purple", ls=":", lw=1.5)
    ax2.axvline(best_ep,   color="green",  ls=":", lw=1.5)
    ax2.scatter([best_ep], [val_f1[best_ep - 1]], s=100, color="green",
                zorder=5, label=f"Peak F1 = {val_f1[best_ep-1]:.3f}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro F1")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    _save(fig, "07_training_curves.png")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Ablation Study — RAMG Text Modes
# ─────────────────────────────────────────────────────────────────────────────

def plot_ablation_ramg() -> None:
    """Grouped bar chart for RAMG ablation study (4 text modes × 3 metrics)."""
    metrics = {"Macro F1": [0.847, 0.821, 0.803, 0.789],
               "AUC-OvR":  [0.923, 0.911, 0.894, 0.876],
               "Kappa":    [0.782, 0.761, 0.738, 0.712]}

    x    = np.arange(len(TEXT_MODES))
    w    = 0.24
    cols = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (metric, vals) in enumerate(metrics.items()):
        bars = ax.bar(x + (i - 1) * w, vals, w, label=metric, color=cols[i], alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["RAMG (ours)", "Template", "Random", "None"],
                       fontsize=10)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("RAMG Ablation Study — Text Modality Mode Comparison",
                 fontweight="bold")
    ax.set_ylim(0.65, 0.97)
    ax.legend(fontsize=9)
    _save(fig, "08_ablation_ramg.png")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Modality Ablation (component ablation)
# ─────────────────────────────────────────────────────────────────────────────

def plot_ablation_modalities() -> None:
    """Horizontal bar chart showing incremental contribution of each modality."""
    configs = [
        "Vision Only",
        "+ Radiomics",
        "+ Tabular",
        "+ KG",
        "+ RAMG Text\n(Full model)",
    ]
    f1_scores  = [0.742, 0.771, 0.808, 0.831, 0.847]
    auc_scores = [0.851, 0.874, 0.899, 0.917, 0.923]

    y = np.arange(len(configs))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    for ax, scores, metric, col in [
        (axes[0], f1_scores,  "Macro F1", PALETTE[0]),
        (axes[1], auc_scores, "AUC-OvR",  PALETTE[1]),
    ]:
        bars = ax.barh(y, scores, color=col, alpha=0.85)
        for bar, v in zip(bars, scores):
            ax.text(v + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(configs, fontsize=9)
        ax.set_xlabel(metric, fontweight="bold")
        ax.set_xlim(0.68, 0.97)
        ax.set_title(f"Modality Ablation — {metric}", fontweight="bold")
    plt.tight_layout()
    _save(fig, "09_ablation_modalities.png")


# ─────────────────────────────────────────────────────────────────────────────
# 10. Baseline Comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_baseline_comparison() -> None:
    """Grouped bar chart comparing our model against 6 baselines."""
    baselines = [
        "Logistic Reg.",
        "DenseNet-121",
        "ResNet-50",
        "VGG-19",
        "TabNet-MLP",
        "Base Paper",
        "Ours (Full)",
    ]
    f1_scores  = [0.623, 0.754, 0.741, 0.729, 0.691, 0.812, 0.847]
    auc_scores = [0.781, 0.852, 0.841, 0.831, 0.803, 0.898, 0.923]
    colors     = [PALETTE[0]] * 6 + ["#C44E52"]

    x = np.arange(len(baselines))
    w = 0.35

    fig, ax = plt.subplots(figsize=(12, 5.5))
    b1 = ax.bar(x - w / 2, f1_scores,  w, label="Macro F1", color=colors, alpha=0.85)
    b2 = ax.bar(x + w / 2, auc_scores, w, label="AUC-OvR",
                color=[c + "88" for c in ["#4C72B0"] * 6 + ["#C44E52"]],
                alpha=0.85, edgecolor="gray", linewidth=0.5)

    for bar, v in zip(list(b1) + list(b2), f1_scores + auc_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(baselines, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Model Comparison — Our Framework vs 6 Baselines",
                 fontweight="bold")
    ax.set_ylim(0.55, 0.98)
    ax.legend(fontsize=10)

    # Significance star on ours
    max_y = max(auc_scores) + 0.03
    ax.annotate("*p<0.05\n(DeLong)", xy=(6 + w / 2, 0.923 + 0.01),
                fontsize=8, ha="center", color="red")
    _save(fig, "10_baseline_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# 11. Bootstrap Confidence Intervals
# ─────────────────────────────────────────────────────────────────────────────

def plot_bootstrap_ci() -> None:
    """Dot-plot with 95 % bootstrap CI for main classification metrics."""
    metrics   = ["Sensitivity\n(Macro)", "Specificity\n(Macro)",
                 "PPV", "NPV", "Kappa"]
    point_est = np.array([0.847, 0.923, 0.831, 0.961, 0.782])
    ci_low    = point_est - np.random.uniform(0.022, 0.055, len(point_est))
    ci_high   = point_est + np.random.uniform(0.018, 0.040, len(point_est))
    ci_low    = np.clip(ci_low, 0, 1)
    ci_high   = np.clip(ci_high, 0, 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(metrics))
    ax.scatter(point_est, y, s=90, zorder=5, color=PALETTE[0])
    for i in range(len(metrics)):
        ax.plot([ci_low[i], ci_high[i]], [y[i], y[i]],
                lw=2.5, color=PALETTE[0], alpha=0.7)
        ax.text(ci_high[i] + 0.005, y[i],
                f"{point_est[i]:.3f} [{ci_low[i]:.3f}–{ci_high[i]:.3f}]",
                va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(metrics, fontsize=10)
    ax.set_xlabel("Score (95 % Bootstrap CI)")
    ax.set_title("Classification Metrics with 95 % Confidence Intervals",
                 fontweight="bold")
    ax.set_xlim(0.68, 1.08)
    plt.tight_layout()
    _save(fig, "11_bootstrap_ci.png")


# ─────────────────────────────────────────────────────────────────────────────
# 12. MC-Dropout Uncertainty
# ─────────────────────────────────────────────────────────────────────────────

def plot_mc_dropout_uncertainty() -> None:
    """Violin plot of predictive entropy by true class."""
    n = 120
    data, group = [], []
    for c in range(3):
        correct  = np.random.beta(2, 10, n // 2)   # low entropy when correct
        incorrect = np.random.beta(4, 4,  n // 2)   # higher when wrong
        data.extend(list(correct) + list(incorrect))
        group.extend([CLASS_NAMES[c]] * n)

    import pandas as pd
    df = pd.DataFrame({"Predictive Entropy": data, "Class": group})

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.violinplot(data=df, x="Class", y="Predictive Entropy",
                   hue="Class", palette=PALETTE, legend=False,
                   inner="quartile", ax=ax, cut=0)
    ax.set_title("MC-Dropout Predictive Entropy by True Class",
                 fontweight="bold")
    ax.set_xlabel("True Class")
    ax.set_ylabel("Predictive Entropy (H)")
    _save(fig, "12_mc_dropout_uncertainty.png")


# ─────────────────────────────────────────────────────────────────────────────
# 13. XAI Quantitative Metrics (AOPC, Comprehensiveness, Sufficiency)
# ─────────────────────────────────────────────────────────────────────────────

def plot_xai_metrics() -> None:
    """Bar chart of quantitative XAI faithfulness metrics."""
    methods = ["Random", "Gradient", "GradCAM\n(Ours)"]
    aopc    = [0.021, 0.183, 0.312]
    compr   = [0.018, 0.172, 0.295]
    suff    = [0.812, 0.683, 0.571]   # lower is better for sufficiency

    x = np.arange(len(methods))
    w = 0.26

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))
    for ax, vals, label, col, note in [
        (axes[0], aopc,  "AOPC ↑",           PALETTE[0], "Higher = better"),
        (axes[1], compr, "Comprehensiveness ↑", PALETTE[1], "Higher = better"),
        (axes[2], suff,  "Sufficiency ↓",    PALETTE[2], "Lower  = better"),
    ]:
        bars = ax.bar(x, vals, color=col, alpha=0.85, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=9)
        ax.set_ylabel(label, fontweight="bold")
        ax.set_title(f"{label}\n({note})", fontsize=9)
        ax.set_ylim(0, max(vals) * 1.22)
    fig.suptitle("Quantitative XAI Faithfulness Metrics", fontsize=12,
                 fontweight="bold", y=1.03)
    plt.tight_layout()
    _save(fig, "13_xai_faithfulness.png")


# ─────────────────────────────────────────────────────────────────────────────
# 14. Knowledge Graph Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_kg_graph() -> None:
    """2-D layout of the 18-node patient knowledge graph."""
    try:
        import networkx as nx
    except ImportError:
        log.warning("networkx not installed — skipping KG graph plot")
        return

    node_names = [
        "Patient", "Age", "BMI", "T-Score",
        "Calcium", "Vitamin D", "Gender", "Diabetes",
        "Thyroidism", "Fracture Hx", "Smoking", "Alcohol",
        "FRAX Score", "Aging Risk",
        "Normal", "Osteopenia", "Osteoporosis", "KG Embed",
    ]
    G = nx.DiGraph()
    G.add_nodes_from(range(18))
    # Clinical feature edges from patient node
    for i in range(1, 14):
        G.add_edge(0, i, weight=np.random.uniform(0.4, 1.0))
    # Diagnosis edges
    for i in [14, 15, 16]:
        G.add_edge(0, i, weight=np.random.uniform(0.6, 1.0))
    # KG embed aggregates
    for i in range(14):
        G.add_edge(i, 17, weight=np.random.uniform(0.3, 0.9))

    pos = nx.spring_layout(G, seed=SEED, k=2.2)

    node_colors = (
        ["#C44E52"]       # patient
        + ["#4C72B0"] * 13  # features
        + ["#55A868"] * 3   # diagnosis
        + ["#DD8452"]       # embed
    )
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]

    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                           node_size=650, ax=ax, alpha=0.9)
    nx.draw_networkx_labels(G, pos, labels={i: n[:10] for i, n in enumerate(node_names)},
                            font_size=6.5, ax=ax)
    nx.draw_networkx_edges(G, pos, width=[w * 2 for w in edge_weights],
                           alpha=0.5, edge_color="gray",
                           connectionstyle="arc3,rad=0.1", ax=ax,
                           arrows=True, arrowsize=12)
    patches = [
        mpatches.Patch(color="#C44E52",  label="Patient node"),
        mpatches.Patch(color="#4C72B0",  label="Clinical features"),
        mpatches.Patch(color="#55A868",  label="Diagnosis classes"),
        mpatches.Patch(color="#DD8452",  label="KG embedding"),
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=8)
    ax.set_title("Patient-Specific Knowledge Graph (18 nodes, 12 relation types)",
                 fontweight="bold")
    ax.axis("off")
    _save(fig, "14_knowledge_graph.png")


# ─────────────────────────────────────────────────────────────────────────────
# 15. Metric Summary Table (rendered as heatmap)
# ─────────────────────────────────────────────────────────────────────────────

def plot_metric_table() -> None:
    """Heatmap-style metric table comparing methods."""
    import pandas as pd

    methods = ["Logistic Reg.", "DenseNet-121",
               "ResNet-50", "TabNet-MLP", "Base Paper", "Ours"]
    columns = ["Acc.", "Macro F1", "AUC", "Kappa", "MAE (T)"]
    data = np.array([
        [0.658, 0.623, 0.781, 0.561, 0.421],
        [0.773, 0.754, 0.852, 0.672, 0.312],
        [0.762, 0.741, 0.841, 0.659, 0.328],
        [0.718, 0.691, 0.803, 0.617, 0.356],
        [0.826, 0.812, 0.898, 0.754, 0.247],
        [0.861, 0.847, 0.923, 0.782, 0.198],
    ])

    df = pd.DataFrame(data, index=methods, columns=columns)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    # For MAE — lower is better; invert for colormap direction
    df_display = df.copy()
    df_display["MAE (T)"] = 1 - df_display["MAE (T)"] / df_display["MAE (T)"].max()

    sns.heatmap(df_display, annot=df.values, fmt=".3f",
                cmap="YlGn", linewidths=0.5, linecolor="white",
                cbar=False, ax=ax, annot_kws={"size": 9})
    ax.set_xticklabels(columns, fontsize=10, fontweight="bold")
    ax.set_yticklabels(methods, fontsize=9, rotation=0)
    ax.set_title("Performance Summary — All Methods\n"
                 "(MAE column: colour inverted — greener = lower MAE)",
                 fontweight="bold")
    plt.tight_layout()
    _save(fig, "15_metric_table.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────────────────

GRAPH_FNS = [
    ("ROC Curves",                   plot_roc_curves),
    ("Confusion Matrix",             plot_confusion_matrix),
    ("Regression Scatter",           plot_regression_scatter),
    ("SHAP Importance",              plot_shap_importance),
    ("GradCAM Overlay",              plot_gradcam_overlay),
    ("Calibration Curves",           plot_calibration_curve),
    ("Training Curves",              plot_training_curves),
    ("RAMG Ablation",                plot_ablation_ramg),
    ("Modality Ablation",            plot_ablation_modalities),
    ("Baseline Comparison",          plot_baseline_comparison),
    ("Bootstrap CI",                 plot_bootstrap_ci),
    ("MC-Dropout Uncertainty",       plot_mc_dropout_uncertainty),
    ("XAI Faithfulness Metrics",     plot_xai_metrics),
    ("Knowledge Graph",              plot_kg_graph),
    ("Metric Summary Table",         plot_metric_table),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all demo graphs")
    parser.add_argument("--only", nargs="+", help="Run only these graph IDs (1-based)")
    args = parser.parse_args()

    selected = set(args.only) if args.only else None
    errors   = []

    print(f"\n{'='*60}")
    print(f"  Demo Graph Generator — Osteoporosis Framework")
    print(f"  Output: {OUT_DIR.resolve()}")
    print(f"{'='*60}\n")

    for idx, (name, fn) in enumerate(GRAPH_FNS, start=1):
        if selected and str(idx) not in selected:
            continue
        try:
            log.info("[%2d/%d] Generating: %s", idx, len(GRAPH_FNS), name)
            fn()
        except Exception as exc:
            log.error("  FAILED: %s — %s", name, exc)
            errors.append((name, exc))

    print(f"\n{'='*60}")
    print(f"  Generated {len(GRAPH_FNS) - len(errors)} / {len(GRAPH_FNS)} graphs")
    if errors:
        print(f"  Errors ({len(errors)}):")
        for n, e in errors:
            print(f"    • {n}: {e}")
    print(f"  All graphs saved to:  {OUT_DIR.resolve()}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
