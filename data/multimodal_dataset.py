"""
PyTorch Dataset for the multimodal osteoporosis framework.

Returns image, tabular, text, radiomics, and knowledge graph
modalities for each patient sample.
"""

import logging
import random as _random
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.augmentations import apply_clahe
from data.kg_builder import build_patient_graph

logger = logging.getLogger(__name__)

# Constant from radiomics_extractor (avoid circular import)
N_RADIOMICS = 107

CLINICAL_CONTINUOUS = ["age", "menopause_age", "bmi",
                       "calcium_intake", "vitamin_d", "t_score"]
CLINICAL_BINARY     = ["gender", "diabetes", "thyroidism",
                       "fracture_history", "smoking", "alcohol"]

LABEL_NAMES = {0: "Normal", 1: "Osteopenia", 2: "Osteoporosis"}


class OsteoporosisDataset(Dataset):
    """
    Multimodal dataset for bone-density classification.

    Each item returns a dict with:
      image            : (3, 224, 224) float tensor
      tabular          : (12,) float tensor
      clinical_text    : str
      radiomics        : (107,) float tensor (from cache)
      kg_data          : torch_geometric.data.Data
      label            : long scalar
      t_score          : float32 scalar
      has_real_clinical: bool scalar
      patient_id       : str
    """

    def __init__(
        self,
        df: pd.DataFrame,
        config: dict,
        split: str,
        text_cache: Dict[str, dict],
        transforms: Optional[Callable] = None,
        scaler=None,
    ) -> None:
        """
        Parameters
        ----------
        df : pd.DataFrame
            Split-specific subset of combined_dataset.csv.
        config : dict
            Full config dict.
        split : str
            'train', 'val', or 'test'.
        text_cache : dict
            {patient_id: {text, label, mode, source}} from TextCacheBuilder.
        transforms : Callable, optional
            Image transform pipeline.
        scaler : RobustScaler, optional
            Pre-fitted scaler for continuous tabular features.
        """
        self.df         = df.reset_index(drop=True)
        self.config     = config
        self.split      = split
        self.text_cache = text_cache
        self.transforms = transforms
        self.scaler     = scaler
        self.cache_dir  = Path(config["paths"]["cache_dir"])
        self.text_mode  = config.get("experiment", {}).get("text_mode", "ramg")

        # For 'random' mode: pre-build list of all available texts
        self._all_texts: List[str] = (
            [v["text"] for v in text_cache.values() if v.get("text")]
            if text_cache else [""]
        )

        logger.info(
            "OsteoporosisDataset[%s]: %d samples, text_mode=%s",
            split, len(self.df), self.text_mode,
        )

    def __len__(self) -> int:
        return len(self.df)

    # ------------------------------------------------------------------
    # Item retrieval
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        pid = str(row["patient_id"])

        # ---- Image --------------------------------------------------------
        img_tensor = self._load_image(str(row["image_path"]))

        # ---- Tabular -------------------------------------------------------
        tabular = self._get_tabular(row)

        # ---- Clinical text -------------------------------------------------
        if self.text_mode == "none":
            clinical_text = ""
        elif self.text_mode == "random":
            clinical_text = _random.choice(self._all_texts) if self._all_texts else ""
        elif pid in self.text_cache:
            clinical_text = self.text_cache[pid]["text"]
        else:
            clinical_text = self._fallback_text(row)

        # ---- Radiomics (pre-cached) ----------------------------------------
        radiomics = self._load_radiomics(str(row["image_path"]))

        # ---- Knowledge graph -----------------------------------------------
        row_dict = row.to_dict()
        kg_data = build_patient_graph(row_dict, cache_dir=str(self.cache_dir))

        # ---- Labels --------------------------------------------------------
        label    = torch.tensor(int(row["label"]), dtype=torch.long)
        t_score  = torch.tensor(float(row.get("t_score", -1.0) or -1.0),
                                dtype=torch.float32)
        has_real = torch.tensor(bool(row.get("has_real_clinical", False)),
                                dtype=torch.bool)

        return {
            "image":             img_tensor,
            "tabular":           tabular,
            "clinical_text":     clinical_text,
            "radiomics":         radiomics,
            "kg_data":           kg_data,
            "label":             label,
            "t_score":           t_score,
            "has_real_clinical": has_real,
            "patient_id":        pid,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_image(self, path: str) -> torch.Tensor:
        """
        Load and preprocess a single X-ray image.

        Returns zeros tensor on failure.
        """
        img_size = self.config["data"].get("image_size", 224)
        zero = torch.zeros(3, img_size, img_size, dtype=torch.float32)

        if not Path(path).exists():
            logger.warning("Image not found: %s — returning zeros", path)
            return zero

        try:
            pil_img = Image.open(path).convert("L")
            if self.transforms is not None:
                return self.transforms(pil_img)

            # Fallback: manual CLAHE + normalise without albumentations
            arr = np.array(pil_img, dtype=np.float32) / 255.0
            arr = apply_clahe(arr, clip_limit=self.config["data"].get("clahe_clip_limit", 0.03))
            arr_rgb = np.stack([arr, arr, arr], axis=2)   # (H, W, 3)
            tensor = torch.tensor(arr_rgb, dtype=torch.float32).permute(2, 0, 1)
            mean = torch.tensor(self.config["data"]["imagenet_mean"]).view(3, 1, 1)
            std  = torch.tensor(self.config["data"]["imagenet_std"]).view(3, 1, 1)
            tensor = (tensor - mean) / std
            # Resize via interpolation
            tensor = torch.nn.functional.interpolate(
                tensor.unsqueeze(0), size=(img_size, img_size), mode="bilinear",
                align_corners=False
            ).squeeze(0)
            return tensor
        except Exception as exc:
            logger.warning("Failed to load image %s: %s", path, exc)
            return zero

    def _get_tabular(self, row: pd.Series) -> torch.Tensor:
        """
        Extract and scale tabular features.

        Continuous features are scaled with pre-fitted RobustScaler.
        Binary features are returned as float.

        Returns
        -------
        torch.Tensor of shape (12,).
        """
        # Continuous features
        cont_vals = []
        for col in CLINICAL_CONTINUOUS:
            v = row.get(col, 0.0)
            try:
                v = float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else 0.0
            except Exception:
                v = 0.0
            cont_vals.append(v)

        cont_arr = np.array(cont_vals, dtype=np.float32).reshape(1, -1)
        if self.scaler is not None:
            try:
                cont_arr = self.scaler.transform(cont_arr).astype(np.float32)
            except Exception:
                pass
        cont_tensor = torch.tensor(cont_arr.flatten(), dtype=torch.float32)

        # Binary features
        bin_vals = []
        for col in CLINICAL_BINARY:
            v = row.get(col, 0.0)
            try:
                v = float(v) if v is not None else 0.0
            except Exception:
                v = 0.0
            bin_vals.append(v)
        bin_tensor = torch.tensor(bin_vals, dtype=torch.float32)

        return torch.cat([cont_tensor, bin_tensor], dim=0)   # (12,)

    def _load_radiomics(self, image_path: str) -> torch.Tensor:
        """
        Load pre-computed radiomics from cache.

        Returns zero tensor if not found (precompute_all.py handles extraction).
        """
        stem = Path(image_path).stem
        cache_file = self.cache_dir / f"{stem}_radiomics.npy"
        if cache_file.exists():
            try:
                arr = np.load(cache_file).astype(np.float32)
                if arr.shape == (N_RADIOMICS,):
                    return torch.tensor(arr, dtype=torch.float32)
            except Exception:
                pass
        return torch.zeros(N_RADIOMICS, dtype=torch.float32)

    def _fallback_text(self, row: pd.Series) -> str:
        """Generate a minimal clinical note when text cache misses."""
        label = int(row.get("label", 1))
        age = int(row.get("age", 60) or 60)
        gender = float(row.get("gender", 0.5) or 0.5)
        gender_str = "female" if gender >= 0.5 else "male"
        dx = LABEL_NAMES.get(label, "bone condition")
        return (
            f"Clinical note for {age}-year-old {gender_str} patient "
            f"with {dx}. T-score: {row.get('t_score', -1.0):.2f}."
        )


