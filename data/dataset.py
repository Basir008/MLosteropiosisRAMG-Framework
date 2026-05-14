"""PyTorch Dataset for multimodal osteoporosis modeling."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Mapping, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset

from data import kg_builder

SplitName = Literal["train", "val", "test"]


def compute_split_indices(
    labels: np.ndarray, cfg: Mapping[str, Any], split_name: SplitName
) -> np.ndarray:
    """Deterministic stratified partitioning using train_split / remainder splits."""
    train_ratio = float(cfg["data"]["train_split"])
    val_ratio = float(cfg["data"]["val_split"])
    test_ratio = float(cfg["data"]["test_split"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_split + val_split + test_split must equal 1.0.")
    rng = int(cfg["training"]["seed"])
    idx_all = np.arange(len(labels))
    remainder_ratio = float(val_ratio + test_ratio)
    stage1 = StratifiedShuffleSplit(
        n_splits=1,
        train_size=float(train_ratio),
        test_size=remainder_ratio,
        random_state=rng,
    )
    train_idx_rel, remainder_rel = next(stage1.split(idx_all, labels))
    remainder_idx = remainder_rel.astype(np.int64)
    remainder_labels = labels[remainder_idx]
    frac_val_within_remainder = float(val_ratio / remainder_ratio)

    stage2 = StratifiedShuffleSplit(
        n_splits=1,
        train_size=1.0 - frac_val_within_remainder,
        test_size=frac_val_within_remainder,
        random_state=rng + 1,
    )
    test_rel_within_rest, val_rel_within_rest = next(stage2.split(remainder_idx, remainder_labels))
    rest_val_idx = remainder_idx[val_rel_within_rest]
    rest_test_idx = remainder_idx[test_rel_within_rest]
    train_idx_abs = idx_all[train_idx_rel]

    if split_name == "train":
        return train_idx_abs.astype(np.int64)
    if split_name == "val":
        return rest_val_idx.astype(np.int64)
    return rest_test_idx.astype(np.int64)


def fit_save_scaler(
    dataframe: pd.DataFrame, train_indices: np.ndarray, cfg: Mapping[str, Any]
) -> RobustScaler:
    """Fit RobustScaler solely on continuous clinical variables from the train split."""
    continuous_cols = (
        "age",
        "menopause_age",
        "bmi",
        "calcium_intake",
        "vitamin_d",
        "t_score_prior",
    )
    train_df = dataframe.iloc[train_indices].copy()
    females = train_df["gender"].astype(float) > 0.5
    menopause = train_df["menopause_age"].astype(float).copy()
    menopause.loc[~females] = 0.0
    mat = pd.DataFrame(
        {
            "age": train_df["age"].astype(float),
            "menopause_age": menopause.astype(float),
            "bmi": train_df["bmi"].astype(float),
            "calcium_intake": train_df["calcium_intake"].astype(float),
            "vitamin_d": train_df["vitamin_d"].astype(float),
            "t_score_prior": train_df.get(
                "t_score_prior",
                pd.Series(np.zeros(len(train_df)), index=train_df.index),
            ).astype(float),
        }
    ).values.astype(np.float32)
    scaler = RobustScaler().fit(mat)
    path = Path(str(cfg["data"]["scaler_path"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "columns": continuous_cols}, path)
    return scaler


def load_scaler_bundle(cfg: Mapping[str, Any]) -> Tuple[RobustScaler, Tuple[str, ...]]:
    path = Path(str(cfg["data"]["scaler_path"]))
    if not path.exists():
        raise FileNotFoundError(f"Scaler missing at {path}. Fit via prepare_train_scaler.")
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "scaler" in bundle:
        scaler: RobustScaler = bundle["scaler"]
        cols: Tuple[str, ...] = tuple(bundle.get("columns", ("age", "menopause_age", "bmi", "calcium_intake", "vitamin_d", "t_score_prior")))
        return scaler, cols
    bundle_scaler = bundle  # type: ignore[assignment]
    return bundle_scaler, ("age", "menopause_age", "bmi", "calcium_intake", "vitamin_d", "t_score_prior")


def prepare_train_scaler(csv_path: Path, cfg: Mapping[str, Any]) -> None:
    """Fit and persist RobustScaler exactly once."""
    scaler_path = Path(str(cfg["data"]["scaler_path"]))
    if scaler_path.exists():
        return
    df_full = pd.read_csv(csv_path)
    if "t_score_prior" not in df_full.columns:
        df_full["t_score_prior"] = 0.0
    strat_col = str(cfg["data"]["stratify_by"])
    labels_np = df_full[strat_col].astype(int).values
    train_idx = compute_split_indices(labels_np.astype(int), cfg, "train")
    fit_save_scaler(df_full, train_idx, cfg)


def load_image_rgb(path: Path, image_size: int) -> np.ndarray:
    """Load grayscale PNG, resize, duplicate channels to mimic RGB CNN inputs."""
    pil = Image.open(path).convert("L")
    pil = pil.resize((int(image_size), int(image_size)), Image.BICUBIC)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    chw = np.stack([arr, arr, arr], axis=0)
    return chw.astype(np.float32)


def _resolve_row_image_path(image_dir: Path, row: pd.Series) -> Path:
    for key in ("image", "filename", "filepath", "image_path", "Image", "IMAGE"):
        if key in row and pd.notna(row[key]):
            cand = Path(str(row[key]))
            if cand.is_file():
                return cand
            cand2 = image_dir / cand.name
            if cand2.exists():
                return cand2
    raise ValueError(f"Cannot resolve image path for row containing keys: {list(row.index)}")


class OsteoporosisDataset(Dataset):
    """Multimodal knee radiography dataset with ontology graphs and radiomics caches."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        split_name: SplitName,
        augment_transform: Callable[[Dict[str, Any]], Dict[str, Any]],
        ontology_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.paths = cfg["paths"]
        self.data_cfg = cfg["data"]
        self.training_cfg = cfg["training"]
        csv_path = Path(str(self.paths["data_csv"]))
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found at {csv_path}")

        if split_name == "train":
            prepare_train_scaler(csv_path, cfg)

        df = pd.read_csv(csv_path)
        if "t_score_prior" not in df.columns:
            df["t_score_prior"] = 0.0

        strat_col = str(cfg["data"]["stratify_by"])
        labels_np = df[strat_col].astype(int).values
        idx = compute_split_indices(labels_np, cfg, split_name)
        self.frame = df.iloc[idx].reset_index(drop=True)

        self.scaler, _cols = load_scaler_bundle(cfg)
        self.image_dir = Path(str(self.paths["image_dir"]))
        self.augment = augment_transform
        self.ontology_dir = Path(ontology_dir)
        self.split_name = split_name

        self.radiomics = None
        try:
            from data.radiomics_extractor import RadiomicsExtractor

            self.radiomics = RadiomicsExtractor(cfg)
        except Exception as exc:
            warnings.warn(f"RadiomicsExtractor unavailable ({exc}); using zeros.")

    def __len__(self) -> int:
        return len(self.frame)

    def _clinical_components(self, row: pd.Series) -> Tuple[torch.Tensor, Dict[str, Any]]:
        gender = float(row["gender"]) if pd.notna(row["gender"]) else 0.0
        menopause_raw = float(row["menopause_age"]) if gender > 0.5 else 0.0
        kg_row_raw = {
            "diabetes": int(row["diabetes"]),
            "thyroidism": int(row["thyroidism"]),
            "fracture_history": int(row["fracture_history"]),
            "vitamin_d": float(row["vitamin_d"]),
        }
        continuous = np.array(
            [
                [
                    float(row["age"]),
                    menopause_raw,
                    float(row["bmi"]),
                    float(row["calcium_intake"]),
                    float(row["vitamin_d"]),
                    float(row.get("t_score_prior", 0.0)),
                ]
            ],
            dtype=np.float32,
        )
        cont_scaled_vec = self.scaler.transform(continuous)[0]

        feats_tensor = torch.tensor(
            [
                cont_scaled_vec[0],
                gender,
                cont_scaled_vec[1],
                float(row["diabetes"]),
                float(row["thyroidism"]),
                float(row["fracture_history"]),
                float(row["smoking"]),
                float(row["alcohol"]),
                cont_scaled_vec[2],
                cont_scaled_vec[3],
                cont_scaled_vec[4],
                cont_scaled_vec[5],
            ],
            dtype=torch.float32,
        )
        return feats_tensor, kg_row_raw

    def _radiomics_tensor(self, image_path: Path) -> torch.Tensor:
        radiomics_dim = int(self.cfg["model"]["radiomics_dim"])
        if self.radiomics is None:
            warnings.warn(f"Returning zero radiomics for {image_path.name}.")
            return torch.zeros(radiomics_dim, dtype=torch.float32)
        cached = self.radiomics.load_cached(image_path)
        if cached is None:
            warnings.warn(f"Synchronous radiomics extraction for {image_path}.")
        vec_np = self.radiomics.extract_or_load(image_path, save=True)
        vec = torch.tensor(vec_np, dtype=torch.float32)
        if vec.numel() != radiomics_dim:
            raise ValueError("Radiomics length mismatch versus config.")
        return vec

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.frame.iloc[int(idx)]
        img_path = _resolve_row_image_path(self.image_dir, row)

        chw_base = load_image_rgb(img_path, int(self.data_cfg["image_size"]))
        sample_dict = dict(self.augment({"image": chw_base}))
        image_tensor = sample_dict["image"]

        clinical, kg_raw = self._clinical_components(row)
        radiomics = self._radiomics_tensor(img_path)
        # Build rich patient-specific KG — new signature takes only clinical_row dict
        full_clinical_row = {
            "age":              float(row.get("age",              60.0)),
            "gender":           float(row.get("gender",           0)),
            "bmi":              float(row.get("bmi",              25.0)),
            "vitamin_d":        float(row.get("vitamin_d",        30.0)),
            "calcium_intake":   float(row.get("calcium_intake",   1000.0)),
            "diabetes":         int(row.get("diabetes",           0)),
            "thyroidism":       int(row.get("thyroidism",         0)),
            "fracture_history": int(row.get("fracture_history",   0)),
            "smoking":          int(row.get("smoking",            0)),
            "alcohol":          int(row.get("alcohol",            0)),
            "menopause_age":    float(row.get("menopause_age",    50.0)),
            "t_score":          float(row.get("t_score",          -1.0)),
        }
        kg_data = kg_builder.build_patient_graph(full_clinical_row)

        label = torch.tensor(int(row["label"]), dtype=torch.long)
        t_score_target = torch.tensor(float(row["t_score"]), dtype=torch.float32)

        return {
            "image": image_tensor,
            "clinical": clinical,
            "radiomics": radiomics,
            "kg": kg_data,
            "label": label,
            "t_score": t_score_target,
            "clinical_row_raw": kg_raw,
            "gender": torch.tensor(float(row["gender"]), dtype=torch.float32),
            "vitamin_d": torch.tensor(float(row["vitamin_d"]), dtype=torch.float32),
            "filepath": str(img_path),
        }
