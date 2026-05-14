"""
Dataset combiner for the osteoporosis multimodal framework.
Merges Mendeley (knee-x-ray-osteoporosis-database) and
multi-class folder datasets into a single combined_dataset.csv.
"""

import hashlib
import logging
import os
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Synthetic clinical feature defaults by class (population statistics)
CLASS_CLINICAL_DEFAULTS: Dict[int, Dict] = {
    0: {  # Normal
        "age": 52.0, "bmi": 26.5, "vitamin_d": 32.0,
        "calcium_intake": 1100.0, "t_score": -0.3,
        "diabetes_p": 0.08, "thyroidism_p": 0.05,
        "fracture_p": 0.04, "smoking_p": 0.18, "alcohol_p": 0.12,
        "menopause_age": 51.0, "gender_female_p": 0.55,
    },
    1: {  # Osteopenia
        "age": 61.0, "bmi": 24.2, "vitamin_d": 22.0,
        "calcium_intake": 900.0, "t_score": -1.7,
        "diabetes_p": 0.15, "thyroidism_p": 0.10,
        "fracture_p": 0.12, "smoking_p": 0.22, "alcohol_p": 0.16,
        "menopause_age": 49.5, "gender_female_p": 0.62,
    },
    2: {  # Osteoporosis
        "age": 70.0, "bmi": 22.1, "vitamin_d": 14.0,
        "calcium_intake": 750.0, "t_score": -2.9,
        "diabetes_p": 0.22, "thyroidism_p": 0.15,
        "fracture_p": 0.35, "smoking_p": 0.25, "alcohol_p": 0.18,
        "menopause_age": 47.0, "gender_female_p": 0.72,
    },
}

# Noise scale factors for continuous features (std as fraction of mean)
NOISE_SCALE: Dict[str, float] = {
    "age": 0.12, "bmi": 0.10, "vitamin_d": 0.20,
    "calcium_intake": 0.15, "t_score": 0.18, "menopause_age": 0.08,
}

# All possible column name variants → standard names
COLUMN_ALIASES: Dict[str, List[str]] = {
    "patient_id":       ["patient_id", "patient id", "patientid", "id", "pid", "subject_id"],
    "image_path":       ["image_path", "image path", "imagepath", "img_path", "filepath", "file_path", "filename", "image"],
    "label":            ["label", "class", "diagnosis", "grade", "category", "osteoporosis_class", "condition"],
    "t_score":          ["t_score", "t score", "tscore", "t-score", "bone_density", "bmd"],
    "age":              ["age", "patient_age", "age_years"],
    "gender":           ["gender", "sex", "patient_sex", "patient_gender"],
    "bmi":              ["bmi", "body_mass_index", "body mass index"],
    "diabetes":         ["diabetes", "diabetes_mellitus", "dm", "diabetic"],
    "thyroidism":       ["thyroidism", "thyroid", "hyperthyroidism", "thyroid_disorder"],
    "fracture_history": ["fracture_history", "fracture history", "prev_fracture", "prior_fracture", "fracture"],
    "smoking":          ["smoking", "smoker", "tobacco"],
    "alcohol":          ["alcohol", "alcohol_use", "drinking"],
    "calcium_intake":   ["calcium_intake", "calcium intake", "calcium", "ca_intake"],
    "vitamin_d":        ["vitamin_d", "vitamin d", "vitd", "vit_d", "vitamin_d_level"],
    "menopause_age":    ["menopause_age", "menopause age", "age_menopause", "menopause"],
}

LABEL_NAME_MAP: Dict[str, int] = {
    "normal": 0, "healthy": 0, "control": 0,
    "osteopenia": 1, "low bone mass": 1, "borderline": 1,
    "osteoporosis": 2, "severe": 2,
}


class DatasetCombiner:
    """Combines Mendeley + multi-class folder datasets into one DataFrame."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fuzzy_match_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rename columns to standard names using fuzzy matching."""
        rename_map: Dict[str, str] = {}
        df_cols_lower = {c.lower().strip(): c for c in df.columns}
        for std_name, aliases in COLUMN_ALIASES.items():
            if std_name in df.columns:
                continue
            for alias in aliases:
                alias_l = alias.lower().strip()
                for col_l, col_orig in df_cols_lower.items():
                    if alias_l in col_l or col_l in alias_l:
                        rename_map[col_orig] = std_name
                        break
                if std_name in rename_map.values():
                    break
        df = df.rename(columns=rename_map)
        return df

    def _normalise_label(self, raw_label) -> Optional[int]:
        """Convert raw label (string or int) to 0/1/2."""
        if pd.isna(raw_label):
            return None
        s = str(raw_label).strip().lower()
        # Try integer first
        try:
            v = int(float(s))
            if v in (0, 1, 2):
                return v
        except (ValueError, TypeError):
            pass
        for key, val in LABEL_NAME_MAP.items():
            if key in s:
                return val
        return None

    def _resolve_image_path(
        self,
        row_info: str,
        image_files: Dict[str, str],
        row_idx: int,
    ) -> Optional[str]:
        """
        Try to resolve an image path from CSV row info by:
        1. Direct path exists
        2. Stem match in image_files dict
        3. Index-based fallback
        """
        if isinstance(row_info, str) and row_info.strip():
            candidate = Path(row_info.strip())
            if candidate.exists():
                return str(candidate)
            stem = candidate.stem.lower()
            if stem in image_files:
                return image_files[stem]

        # Index-based fallback
        file_list = list(image_files.values())
        if row_idx < len(file_list):
            return file_list[row_idx]
        return None

    def _generate_synthetic_clinical(
        self, label: int
    ) -> Dict[str, float]:
        """Generate synthetic clinical features from published population statistics."""
        defaults = CLASS_CLINICAL_DEFAULTS[label]
        rng = self.rng

        def noisy(key: str, mean: float) -> float:
            scale = NOISE_SCALE.get(key, 0.10)
            return float(np.clip(rng.normal(mean, abs(mean) * scale), 0, None))

        def bernoulli(p: float) -> int:
            return int(rng.binomial(1, p))

        is_female = bernoulli(defaults["gender_female_p"])
        men_age = (
            noisy("menopause_age", defaults["menopause_age"])
            if is_female
            else 0.0
        )

        return {
            "age":              noisy("age", defaults["age"]),
            "bmi":              noisy("bmi", defaults["bmi"]),
            "vitamin_d":        noisy("vitamin_d", defaults["vitamin_d"]),
            "calcium_intake":   noisy("calcium_intake", defaults["calcium_intake"]),
            "t_score":          noisy("t_score", defaults["t_score"]),
            "gender":           float(is_female),
            "diabetes":         float(bernoulli(defaults["diabetes_p"])),
            "thyroidism":       float(bernoulli(defaults["thyroidism_p"])),
            "fracture_history": float(bernoulli(defaults["fracture_p"])),
            "smoking":          float(bernoulli(defaults["smoking_p"])),
            "alcohol":          float(bernoulli(defaults["alcohol_p"])),
            "menopause_age":    men_age,
        }

    # ------------------------------------------------------------------
    # Public loaders
    # ------------------------------------------------------------------

    def load_mendeley(self, mendeley_dir: str) -> pd.DataFrame:
        """
        Load the Mendeley knee-x-ray-osteoporosis-database.

        Parameters
        ----------
        mendeley_dir : str
            Root directory of the Mendeley dataset.

        Returns
        -------
        pd.DataFrame with standard columns.
        """
        mendeley_dir = Path(mendeley_dir)
        logger.info("Loading Mendeley dataset from %s", mendeley_dir)

        # Locate CSV
        csv_files = list(mendeley_dir.glob("*.csv"))
        if not csv_files:
            csv_files = list(mendeley_dir.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV found in {mendeley_dir}")
        csv_path = csv_files[0]
        logger.info("  Found CSV: %s", csv_path)

        df_raw = pd.read_csv(csv_path)
        logger.info("  CSV shape: %s", df_raw.shape)
        df = self._fuzzy_match_columns(df_raw)

        # Build image file lookup from images/ subdirectory
        image_dirs = list(mendeley_dir.rglob("images")) + [mendeley_dir]
        image_files: Dict[str, str] = {}
        for img_dir in image_dirs:
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
                for p in Path(img_dir).rglob(ext):
                    image_files[p.stem.lower()] = str(p)

        logger.info("  Found %d image files", len(image_files))

        rows = []
        for idx, row in df.iterrows():
            label_raw = row.get("label", None)
            label = self._normalise_label(label_raw)
            if label is None:
                continue

            img_info = row.get("image_path", "")
            img_path = self._resolve_image_path(img_info, image_files, idx)
            if img_path is None or not Path(img_path).exists():
                logger.debug("  Row %d: image not found, skipping", idx)
                continue

            pid_raw = row.get("patient_id", None)
            if pd.isna(pid_raw) or str(pid_raw).strip() == "":
                pid = hashlib.md5(img_path.encode()).hexdigest()[:12]
            else:
                pid = str(pid_raw).strip()

            record = {
                "patient_id":         pid,
                "image_path":         img_path,
                "label":              label,
                "t_score":            float(row.get("t_score", -1.0) or -1.0),
                "age":                float(row.get("age", 60.0) or 60.0),
                "gender":             float(1 if str(row.get("gender", "F")).strip().upper()[0] in ("F", "1") else 0),
                "bmi":                float(row.get("bmi", 25.0) or 25.0),
                "diabetes":           float(row.get("diabetes", 0) or 0),
                "thyroidism":         float(row.get("thyroidism", 0) or 0),
                "fracture_history":   float(row.get("fracture_history", 0) or 0),
                "smoking":            float(row.get("smoking", 0) or 0),
                "alcohol":            float(row.get("alcohol", 0) or 0),
                "calcium_intake":     float(row.get("calcium_intake", 1000.0) or 1000.0),
                "vitamin_d":          float(row.get("vitamin_d", 25.0) or 25.0),
                "menopause_age":      float(row.get("menopause_age", 0.0) or 0.0),
                "has_real_clinical":  True,
                "dataset_source":     "mendeley",
            }
            rows.append(record)

        result = pd.DataFrame(rows)
        logger.info("  Mendeley loaded: %d valid samples", len(result))
        return result

    def load_folder_dataset(self, data_dir: str, source: str) -> pd.DataFrame:
        """
        Load a folder-organised dataset (Normal/Osteopenia/Osteoporosis subfolders).

        Parameters
        ----------
        data_dir : str
            Root directory containing class subfolders.
        source : str
            Dataset source name (e.g. 'multiclass').

        Returns
        -------
        pd.DataFrame with standard columns (synthetic clinical features).
        """
        data_dir = Path(data_dir)
        logger.info("Loading folder dataset from %s", data_dir)

        folder_label_map: Dict[str, int] = {}
        for entry in data_dir.rglob("*"):
            if not entry.is_dir():
                continue
            name_lower = entry.name.lower()
            for key, val in LABEL_NAME_MAP.items():
                if key in name_lower:
                    folder_label_map[str(entry)] = val
                    break

        if not folder_label_map:
            raise FileNotFoundError(
                f"No Normal/Osteopenia/Osteoporosis folders found in {data_dir}"
            )

        rows = []
        for folder_path, label in folder_label_map.items():
            folder = Path(folder_path)
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
                for img_path in folder.glob(ext):
                    pid = hashlib.md5(str(img_path).encode()).hexdigest()[:12]
                    synthetic = self._generate_synthetic_clinical(label)
                    record = {
                        "patient_id":         pid,
                        "image_path":         str(img_path),
                        "label":              label,
                        "has_real_clinical":  False,
                        "dataset_source":     source,
                        **synthetic,
                    }
                    rows.append(record)

        result = pd.DataFrame(rows)
        logger.info("  Folder dataset '%s' loaded: %d samples", source, len(result))
        return result

    def combine_and_save(
        self,
        mendeley_dir: str,
        multiclass_dir: str,
        output_path: str,
    ) -> pd.DataFrame:
        """
        Combine all datasets, deduplicate, validate, and save to CSV.

        Parameters
        ----------
        mendeley_dir : str
        multiclass_dir : str
        output_path : str

        Returns
        -------
        pd.DataFrame — combined dataset.
        """
        parts: List[pd.DataFrame] = []

        try:
            df_mendeley = self.load_mendeley(mendeley_dir)
            parts.append(df_mendeley)
        except Exception as exc:
            logger.error("Failed to load Mendeley dataset: %s", exc)

        try:
            df_multi = self.load_folder_dataset(multiclass_dir, "multiclass")
            parts.append(df_multi)
        except Exception as exc:
            logger.error("Failed to load multiclass dataset: %s", exc)

        if not parts:
            raise RuntimeError("No datasets could be loaded.")

        combined = pd.concat(parts, ignore_index=True)
        logger.info("Before deduplication: %d rows", len(combined))

        # Deduplicate on image_path
        combined = combined.drop_duplicates(subset=["image_path"])
        logger.info("After deduplication: %d rows", len(combined))

        # Drop rows with invalid labels
        combined = combined.dropna(subset=["label"])
        combined = combined[combined["label"].isin([0, 1, 2])]

        # Drop rows with missing images
        valid_mask = combined["image_path"].apply(lambda p: Path(str(p)).exists())
        n_dropped = (~valid_mask).sum()
        if n_dropped > 0:
            logger.warning("Dropping %d rows with missing image files", n_dropped)
        combined = combined[valid_mask].reset_index(drop=True)

        # Ensure all standard columns exist
        for col in ["t_score", "age", "gender", "bmi", "diabetes", "thyroidism",
                    "fracture_history", "smoking", "alcohol", "calcium_intake",
                    "vitamin_d", "menopause_age"]:
            if col not in combined.columns:
                combined[col] = 0.0

        combined["label"] = combined["label"].astype(int)
        combined["has_real_clinical"] = combined["has_real_clinical"].astype(bool)

        # Save
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_path, index=False)
        logger.info("Saved combined dataset to %s", out_path)

        # Statistics
        logger.info("=" * 60)
        logger.info("COMBINED DATASET STATISTICS")
        logger.info("  Total samples     : %d", len(combined))
        logger.info("  By source:")
        for src, grp in combined.groupby("dataset_source"):
            logger.info("    %-15s: %d", src, len(grp))
        logger.info("  By label:")
        label_names = {0: "Normal", 1: "Osteopenia", 2: "Osteoporosis"}
        for lbl, grp in combined.groupby("label"):
            logger.info("    %-15s: %d", label_names[lbl], len(grp))
        real_count = combined["has_real_clinical"].sum()
        synth_count = len(combined) - real_count
        logger.info("  Real clinical     : %d", real_count)
        logger.info("  Synthetic clinical: %d", synth_count)
        logger.info("=" * 60)

        return combined
