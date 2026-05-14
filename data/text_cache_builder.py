"""
Text cache builder for the osteoporosis multimodal framework.

Generates patient_texts.json mapping patient_id → text/mode/source.
Mendeley patients use RAMG (BM25 retrieval from MTSamples).
Folder-dataset patients use template-generated clinical narratives.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml

from data.mtsamples_processor import MTSamplesProcessor
from data.bm25_retriever import BM25ClinicalRetriever

logger = logging.getLogger(__name__)

LABEL_NAMES = {0: "Normal", 1: "Osteopenia", 2: "Osteoporosis"}


class TextCacheBuilder:
    """
    Builds and persists the patient text cache.

    For Mendeley patients: BM25-retrieved MTSamples snippets (RAMG).
    For synthetic patients: template-generated clinical prose.
    """

    def __init__(self, config_path: str) -> None:
        """
        Parameters
        ----------
        config_path : str
            Path to config.yaml.
        """
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        paths = self.config["paths"]
        self._cache_path = Path(paths.get("text_cache",
                                          Path(paths["cache_dir"]) / "patient_texts.json"))
        self._bm25_index_path = paths.get("bm25_index",
                                           str(Path(paths["cache_dir"]) / "bm25_index.pkl"))
        self._cache_dir = Path(paths["cache_dir"])
        self._mtsamples_csv = paths["mtsamples_csv"]

        self._processor: Optional[MTSamplesProcessor] = None
        self._retriever: Optional[BM25ClinicalRetriever] = None

    # ------------------------------------------------------------------
    # Lazy initialisation of MTSamples + BM25
    # ------------------------------------------------------------------

    def _ensure_retriever(self) -> None:
        if self._retriever is not None:
            return
        logger.info("Initialising MTSamplesProcessor…")
        self._processor = MTSamplesProcessor(
            csv_path=self._mtsamples_csv,
            cache_dir=str(self._cache_dir),
        )
        corpus = self._processor.load_and_filter()
        logger.info("Building BM25 retriever on %d notes…", len(corpus))
        self._retriever = BM25ClinicalRetriever(
            corpus=corpus,
            index_cache=self._bm25_index_path,
        )

    # ------------------------------------------------------------------
    # Template text generation
    # ------------------------------------------------------------------

    def _template_text(self, row: dict, label: int) -> str:
        """
        Generate a clinical narrative from tabular features.

        Parameters
        ----------
        row : dict
        label : int

        Returns
        -------
        str
        """
        def _f(key: str, default: float = 0.0) -> float:
            try:
                v = row.get(key, default)
                return float(v) if v is not None else default
            except Exception:
                return default

        age = int(_f("age", 60))
        bmi = round(_f("bmi", 25), 1)
        vit_d = round(_f("vitamin_d", 25), 1)
        calcium = int(_f("calcium_intake", 1000))
        t_score = round(_f("t_score", -1.0), 2)
        gender_val = _f("gender", 0.5)
        gender_str = "female" if gender_val >= 0.5 else "male"
        diabetes = _f("diabetes", 0)
        thyroid = _f("thyroidism", 0)
        fracture = _f("fracture_history", 0)
        smoking = _f("smoking", 0)
        alcohol = _f("alcohol", 0)
        men_age = int(_f("menopause_age", 50))

        dx_name = LABEL_NAMES.get(label, "unknown")

        parts = [
            f"Clinical note for a {age}-year-old {gender_str} patient with {dx_name}.",
        ]

        if gender_val >= 0.5 and men_age > 0:
            parts.append(f"Patient experienced menopause at age {men_age}.")

        parts.append(f"Body mass index (BMI) is {bmi} kg/m².")

        if vit_d < 12:
            parts.append(f"Severe vitamin D deficiency noted (level: {vit_d} ng/mL).")
        elif vit_d < 20:
            parts.append(f"Vitamin D insufficiency (level: {vit_d} ng/mL).")
        else:
            parts.append(f"Vitamin D level within acceptable range ({vit_d} ng/mL).")

        if calcium < 800:
            parts.append(f"Critically low calcium intake ({calcium} mg/day); supplementation advised.")
        elif calcium < 1000:
            parts.append(f"Low calcium intake ({calcium} mg/day).")
        else:
            parts.append(f"Adequate calcium intake ({calcium} mg/day).")

        parts.append(f"Bone mineral density T-score: {t_score}.")

        comorbidities = []
        if diabetes > 0.5:
            comorbidities.append("diabetes mellitus type 2")
        if thyroid > 0.5:
            comorbidities.append("hyperthyroidism")
        if comorbidities:
            parts.append(f"Comorbidities include: {', '.join(comorbidities)}.")

        if fracture > 0.5:
            parts.append("Prior fragility fracture documented in medical history.")
        if smoking > 0.5:
            parts.append("Active smoker — tobacco use is a known risk factor for bone loss.")
        if alcohol > 0.5:
            parts.append("Significant alcohol consumption noted.")

        if label == 0:
            parts.append("Bone density within normal limits; no pharmacological intervention required.")
        elif label == 1:
            parts.append("Osteopenia confirmed; lifestyle modifications and supplementation recommended.")
        else:
            parts.append("Osteoporosis diagnosed; pharmacological treatment with bisphosphonates or denosumab indicated.")

        return " ".join(parts)

    # ------------------------------------------------------------------
    # Main build method
    # ------------------------------------------------------------------

    def build(
        self,
        df: pd.DataFrame,
        force_rebuild: bool = False,
    ) -> Dict[str, dict]:
        """
        Build the patient text cache from a combined dataset DataFrame.

        Saves to cache/patient_texts.json.

        Parameters
        ----------
        df : pd.DataFrame
            Combined dataset DataFrame.
        force_rebuild : bool
            If True, ignores existing cache and rebuilds.

        Returns
        -------
        Dict[str, dict]
            {patient_id: {text, label, mode, source}}.
        """
        if not force_rebuild and self._cache_path.exists():
            logger.info("Text cache exists at %s — loading.", self._cache_path)
            return self.load()

        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Initialise retriever for Mendeley rows
        self._ensure_retriever()

        patient_texts: Dict[str, dict] = {}
        ramg_count = 0
        template_count = 0

        for _, row in df.iterrows():
            pid   = str(row["patient_id"])
            label = int(row["label"])
            source = str(row.get("dataset_source", "unknown"))

            if source == "mendeley" and self._retriever is not None:
                text = self._retriever.retrieve_and_concat(
                    row.to_dict(), label, top_k=3, max_chars=450
                )
                if not text.strip():
                    text = self._template_text(row.to_dict(), label)
                    mode = "template"
                else:
                    mode = "ramg"
                    ramg_count += 1
            else:
                text = self._template_text(row.to_dict(), label)
                mode = "template"
                template_count += 1

            patient_texts[pid] = {
                "text":   text,
                "label":  label,
                "mode":   mode,
                "source": source,
            }

        # Save cache
        with open(self._cache_path, "w", encoding="utf-8") as f:
            json.dump(patient_texts, f, ensure_ascii=False, indent=2)

        logger.info("Text cache built: %d total (RAMG=%d, Template=%d)",
                    len(patient_texts), ramg_count, template_count)
        return patient_texts

    def load(self) -> Dict[str, dict]:
        """
        Load the patient text cache from disk.

        Raises
        ------
        FileNotFoundError
            If cache has not been built yet. Run precompute_all.py first.
        """
        if not self._cache_path.exists():
            raise FileNotFoundError(
                f"Text cache not found at {self._cache_path}. "
                "Please run:  python precompute_all.py"
            )
        with open(self._cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
