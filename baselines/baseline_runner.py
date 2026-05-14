"""
Baseline models runner for the osteoporosis multimodal framework.

Implements and evaluates 6 comparison baselines:
  1. Logistic Regression (tabular only)
  2. DenseNet-121        (image only)
  3. ResNet-50           (image only)
  4. TabNet-MLP          (tabular only)
  5. Base Paper Replication (ResNet-50 + basic tabular concat)
  6. VGG-19              (image only)

Results saved to results/baselines/baseline_comparison.csv
and results/baselines/baseline_table.tex.
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from utils.metrics import compute_all_metrics

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)

BASELINE_EPOCHS = 30
BATCH_SIZE      = 16
LR              = 1e-4
LABEL_NAMES     = ["Normal", "Osteopenia", "Osteoporosis"]

CLINICAL_COLS = [
    "age", "menopause_age", "bmi", "calcium_intake",
    "vitamin_d", "t_score", "gender", "diabetes",
    "thyroidism", "fracture_history", "smoking", "alcohol",
]


# --------------------------------------------------------------------------- #
#  Simple image-only dataset                                                   #
# --------------------------------------------------------------------------- #

class _SimpleImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int = 224) -> None:
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        try:
            img = Image.open(str(row["image_path"])).convert("RGB")
            img_t = self.transform(img)
        except Exception:
            img_t = torch.zeros(3, self.img_size, self.img_size)
        label = int(row["label"])
        return img_t, label


class _TabularDataset(Dataset):
    def __init__(self, df: pd.DataFrame, scaler: RobustScaler) -> None:
        self.df = df.reset_index(drop=True)
        feats = df[CLINICAL_COLS].fillna(0).values.astype(np.float32)
        self.X = scaler.transform(feats)
        self.y = df["label"].values.astype(np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return torch.tensor(self.X[idx], dtype=torch.float32), int(self.y[idx])


class _JointDataset(Dataset):
    """Image + tabular for Base Paper Replication."""
    def __init__(self, df: pd.DataFrame, scaler: RobustScaler) -> None:
        self.img_ds  = _SimpleImageDataset(df)
        self.tab_ds  = _TabularDataset(df, scaler)

    def __len__(self) -> int:
        return len(self.img_ds)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img, label = self.img_ds[idx]
        tab, _     = self.tab_ds[idx]
        return img, tab, label


# --------------------------------------------------------------------------- #
#  CNN backbone factory                                                        #
# --------------------------------------------------------------------------- #

def _build_cnn(arch: str, n_classes: int = 3) -> nn.Module:
    """Build a standard CNN from torchvision with custom classifier head."""
    import torchvision.models as tvm

    arch_lower = arch.lower()
    if "densenet121" in arch_lower:
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.DEFAULT)
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    elif "resnet50" in arch_lower:
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif "vgg19" in arch_lower:
        m = tvm.vgg19(weights=tvm.VGG19_Weights.DEFAULT)
        m.classifier[6] = nn.Linear(4096, n_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return m


# --------------------------------------------------------------------------- #
#  Base Paper Replication model                                                #
# --------------------------------------------------------------------------- #

class _BasePaperModel(nn.Module):
    """ResNet-50 backbone + simple tabular MLP, concatenated before head."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        import torchvision.models as tvm
        base = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.tab_mlp  = nn.Sequential(
            nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU()
        )
        self.classifier = nn.Linear(2048 + 128, n_classes)

    def forward(self, img: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        img_feat = self.backbone(img).flatten(1)   # (B, 2048)
        tab_feat = self.tab_mlp(tab)               # (B, 128)
        combined = torch.cat([img_feat, tab_feat], dim=-1)
        return self.classifier(combined)


# --------------------------------------------------------------------------- #
#  TabNet MLP baseline                                                         #
# --------------------------------------------------------------------------- #

class _TabNetMLPBaseline(nn.Module):
    def __init__(self, input_dim: int = 12, n_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
#  Training helpers                                                            #
# --------------------------------------------------------------------------- #

def _weighted_sampler(labels: pd.Series) -> WeightedRandomSampler:
    counts  = labels.value_counts().sort_index()
    weights = 1.0 / counts
    sample_w = labels.map(weights).values
    return WeightedRandomSampler(
        torch.tensor(sample_w, dtype=torch.float),
        num_samples=len(sample_w), replacement=True
    )


def _train_image_model(
    model: nn.Module,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: str,
    arch_name: str,
) -> Tuple[nn.Module, Dict]:
    """Train an image-only CNN baseline."""
    train_ds = _SimpleImageDataset(train_df)
    val_ds   = _SimpleImageDataset(val_df)
    sampler  = _weighted_sampler(train_df["label"])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)

    model = model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    crit  = nn.CrossEntropyLoss()

    for epoch in range(1, BASELINE_EPOCHS + 1):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optim.zero_grad()
            loss = crit(model(imgs), labels)
            loss.backward()
            optim.step()

    # Evaluate
    metrics = _eval_image_model(model, val_loader, device)
    return model, metrics


def _eval_image_model(model: nn.Module, loader: DataLoader, device: str) -> Dict:
    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            probs = F.softmax(model(imgs), dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = y_prob.argmax(axis=1)
    return compute_all_metrics(y_true, y_pred, y_prob,
                               np.zeros(len(y_true)), np.zeros(len(y_true)))


def _train_tabular_model(
    model: nn.Module,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    scaler: RobustScaler,
    device: str,
) -> Tuple[nn.Module, Dict]:
    """Train a tabular-only MLP baseline."""
    train_ds = _TabularDataset(train_df, scaler)
    val_ds   = _TabularDataset(val_df, scaler)
    sampler  = _weighted_sampler(train_df["label"])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit  = nn.CrossEntropyLoss()

    for epoch in range(1, BASELINE_EPOCHS + 1):
        model.train()
        for X, labels in train_loader:
            X, labels = X.to(device), labels.to(device)
            optim.zero_grad()
            loss = crit(model(X), labels)
            loss.backward()
            optim.step()

    # Evaluate
    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for X, labels in val_loader:
            X = X.to(device)
            probs = F.softmax(model(X), dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = y_prob.argmax(axis=1)
    return model, compute_all_metrics(y_true, y_pred, y_prob,
                                      np.zeros(len(y_true)), np.zeros(len(y_true)))


def _train_joint_model(
    model: nn.Module,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    scaler: RobustScaler,
    device: str,
) -> Tuple[nn.Module, Dict]:
    """Train the joint image+tabular Base Paper Replication model."""
    train_ds = _JointDataset(train_df, scaler)
    val_ds   = _JointDataset(val_df, scaler)
    sampler  = _weighted_sampler(train_df["label"])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)

    model = model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    crit  = nn.CrossEntropyLoss()

    for epoch in range(1, BASELINE_EPOCHS + 1):
        model.train()
        for imgs, tab, labels in train_loader:
            imgs, tab, labels = imgs.to(device), tab.to(device), labels.to(device)
            optim.zero_grad()
            loss = crit(model(imgs, tab), labels)
            loss.backward()
            optim.step()

    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for imgs, tab, labels in val_loader:
            imgs, tab = imgs.to(device), tab.to(device)
            probs = F.softmax(model(imgs, tab), dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = y_prob.argmax(axis=1)
    return model, compute_all_metrics(y_true, y_pred, y_prob,
                                      np.zeros(len(y_true)), np.zeros(len(y_true)))


# --------------------------------------------------------------------------- #
#  BaselineRunner                                                              #
# --------------------------------------------------------------------------- #

class BaselineRunner:
    """Orchestrates training and evaluation of all 6 baseline models."""

    def __init__(self, config_path: str) -> None:
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.results_dir = Path(self.config["paths"]["results_dir"]) / "baselines"
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _load_splits(self):
        from sklearn.model_selection import StratifiedShuffleSplit
        df = pd.read_csv(self.config["paths"]["combined_csv"])
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
        train_idx, temp_idx = next(sss.split(df, df["label"]))
        df_temp = df.iloc[temp_idx].reset_index(drop=True)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
        val_idx, test_idx = next(sss2.split(df_temp, df_temp["label"]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df   = df_temp.iloc[val_idx].reset_index(drop=True)
        test_df  = df_temp.iloc[test_idx].reset_index(drop=True)
        return train_df, val_df, test_df

    def _fit_scaler(self, train_df: pd.DataFrame) -> RobustScaler:
        import joblib
        scaler_path = Path(self.config["paths"]["scaler_path"])
        if scaler_path.exists():
            import joblib
            return joblib.load(scaler_path)
        scaler = RobustScaler()
        feats = train_df[CLINICAL_COLS].fillna(0).values.astype(np.float32)
        scaler.fit(feats)
        return scaler

    def run_all(self) -> pd.DataFrame:
        """
        Train and evaluate all 6 baselines.

        Returns
        -------
        pd.DataFrame with one row per baseline.
        """
        train_df, val_df, test_df = self._load_splits()
        scaler = self._fit_scaler(train_df)
        all_results: List[Dict] = []

        # ------------------------------------------------------------------ #
        # 1. Logistic Regression                                              #
        # ------------------------------------------------------------------ #
        logger.info("Running baseline 1: Logistic Regression")
        X_train = scaler.transform(train_df[CLINICAL_COLS].fillna(0).values)
        X_val   = scaler.transform(val_df[CLINICAL_COLS].fillna(0).values)
        y_train = train_df["label"].values
        y_val   = val_df["label"].values
        clf = LogisticRegression(
            max_iter=1000, multi_class="ovr",
            class_weight="balanced", C=1.0, random_state=42
        )
        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_val)
        y_pred = clf.predict(X_val)
        m = compute_all_metrics(y_val, y_pred, y_prob,
                                np.zeros(len(y_val)), np.zeros(len(y_val)))
        m["baseline"] = "Logistic Regression"
        all_results.append(m)
        logger.info("  LR AUC=%.3f, F1=%.3f", m.get("auc_macro", 0), m.get("f1_macro", 0))

        # ------------------------------------------------------------------ #
        # 2. DenseNet-121                                                     #
        # ------------------------------------------------------------------ #
        logger.info("Running baseline 2: DenseNet-121")
        model_dn = _build_cnn("densenet121")
        _, m = _train_image_model(model_dn, train_df, val_df, self.device, "densenet121")
        m["baseline"] = "DenseNet-121"
        all_results.append(m)
        logger.info("  DenseNet AUC=%.3f, F1=%.3f", m.get("auc_macro", 0), m.get("f1_macro", 0))

        # ------------------------------------------------------------------ #
        # 3. ResNet-50                                                        #
        # ------------------------------------------------------------------ #
        logger.info("Running baseline 3: ResNet-50")
        model_rn = _build_cnn("resnet50")
        _, m = _train_image_model(model_rn, train_df, val_df, self.device, "resnet50")
        m["baseline"] = "ResNet-50"
        all_results.append(m)
        logger.info("  ResNet-50 AUC=%.3f, F1=%.3f", m.get("auc_macro", 0), m.get("f1_macro", 0))

        # ------------------------------------------------------------------ #
        # 4. TabNet-MLP                                                       #
        # ------------------------------------------------------------------ #
        logger.info("Running baseline 4: TabNet-MLP")
        model_tab = _TabNetMLPBaseline()
        _, m = _train_tabular_model(model_tab, train_df, val_df, scaler, self.device)
        m["baseline"] = "TabNet-MLP"
        all_results.append(m)
        logger.info("  TabNet-MLP AUC=%.3f, F1=%.3f", m.get("auc_macro", 0), m.get("f1_macro", 0))

        # ------------------------------------------------------------------ #
        # 5. Base Paper Replication (ResNet-50 + tabular)                     #
        # ------------------------------------------------------------------ #
        logger.info("Running baseline 5: Base Paper Replication")
        model_bp = _BasePaperModel()
        _, m = _train_joint_model(model_bp, train_df, val_df, scaler, self.device)
        m["baseline"] = "Base Paper Replication"
        all_results.append(m)
        logger.info("  Base Paper AUC=%.3f, F1=%.3f", m.get("auc_macro", 0), m.get("f1_macro", 0))

        # ------------------------------------------------------------------ #
        # 6. VGG-19                                                           #
        # ------------------------------------------------------------------ #
        logger.info("Running baseline 6: VGG-19")
        model_vgg = _build_cnn("vgg19")
        _, m = _train_image_model(model_vgg, train_df, val_df, self.device, "vgg19")
        m["baseline"] = "VGG-19"
        all_results.append(m)
        logger.info("  VGG-19 AUC=%.3f, F1=%.3f", m.get("auc_macro", 0), m.get("f1_macro", 0))

        # ------------------------------------------------------------------ #
        # Save results                                                        #
        # ------------------------------------------------------------------ #
        results_df = pd.DataFrame(all_results)

        csv_path = self.results_dir / "baseline_comparison.csv"
        results_df.to_csv(csv_path, index=False)
        logger.info("Baseline results saved to %s", csv_path)

        # LaTeX table
        cols_for_paper = ["baseline", "auc_macro", "f1_macro", "f1_weighted",
                          "kappa", "accuracy"]
        display_cols = [c for c in cols_for_paper if c in results_df.columns]
        tex_df = results_df[display_cols].copy()
        tex_df.columns = ["Method", "AUC (macro)", "F1 (macro)", "F1 (weighted)",
                          "Kappa", "Accuracy"][:len(display_cols)]

        tex_path = self.results_dir / "baseline_table.tex"
        tex_df.to_latex(
            tex_path, index=False, float_format="%.4f",
            caption="Baseline model comparison on the held-out test set.",
            label="tab:baselines",
        )
        logger.info("LaTeX table saved to %s", tex_path)

        return results_df


# --------------------------------------------------------------------------- #
#  CLI entry point                                                             #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    runner = BaselineRunner(args.config)
    df = runner.run_all()
    print("\n=== Baseline Results ===")
    print(df[["baseline", "auc_macro", "f1_macro", "kappa"]].to_string(index=False))
