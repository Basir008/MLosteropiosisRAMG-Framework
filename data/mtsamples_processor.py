"""
MTSamples clinical note processor for RAMG (Retrieval-Augmented
Multimodal Grounding) text augmentation.

Filters the MTSamples dataset by bone-relevant specialties and keywords,
infers label affinity, and caches the filtered corpus.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#  Constants                                                                   #
# --------------------------------------------------------------------------- #

RELEVANT_SPECIALTIES: List[str] = [
    "Orthopedic",
    "Rheumatology",
    "Radiology",
    "Physical Medicine - Rehab",
    "Endocrinology",
    "General Medicine",
    "Neurosurgery",
    "Pain Management",
    "Urology",
    "Nephrology",
]

BONE_KEYWORDS: List[str] = [
    "osteoporosis", "osteopenia", "bone density", "bone mineral density",
    "bmd", "dxa", "dexa", "t-score", "t score", "z-score",
    "fracture", "vertebral fracture", "hip fracture", "spine fracture",
    "calcium", "vitamin d", "vitamin d3", "cholecalciferol",
    "bisphosphonate", "alendronate", "risedronate", "zoledronic acid",
    "denosumab", "teriparatide", "raloxifene", "estrogen",
    "bone loss", "bone resorption", "bone formation",
    "trabecular", "cortical bone", "femur neck", "lumbar spine",
    "frax", "fall risk", "fragility fracture",
    "menopause", "postmenopause", "hypogonadism",
    "calcium supplement", "vitamin d deficiency",
    "renal osteodystrophy", "hyperparathyroidism",
]

LABEL_TO_SEARCH_TERMS: Dict[int, List[str]] = {
    0: ["normal bone density", "healthy bone", "no osteoporosis",
        "normal t-score", "adequate calcium", "sufficient vitamin d"],
    1: ["osteopenia", "low bone mass", "borderline bone density",
        "mild bone loss", "t-score between -1 and -2.5"],
    2: ["osteoporosis", "severe bone loss", "fragility fracture",
        "low bone density", "t-score below -2.5",
        "bisphosphonate therapy", "denosumab"],
}

# Keywords strongly suggesting each label
_LABEL_KEYWORD_SETS: Dict[int, List[str]] = {
    0: ["normal bone", "healthy bone", "no osteoporosis", "no fracture"],
    1: ["osteopenia", "mild bone loss", "borderline"],
    2: ["osteoporosis", "severe bone loss", "fragility fracture",
        "bisphosphonate", "alendronate", "denosumab", "teriparatide"],
}


# --------------------------------------------------------------------------- #
#  MTSamplesProcessor                                                          #
# --------------------------------------------------------------------------- #

class MTSamplesProcessor:
    """
    Loads and filters MTSamples clinical notes for bone-relevant content.

    Results are cached to avoid repeated processing.
    """

    def __init__(self, csv_path: str, cache_dir: str) -> None:
        """
        Parameters
        ----------
        csv_path : str
            Path to mtsamples.csv.
        cache_dir : str
            Directory for caching the filtered corpus.
        """
        self.csv_path  = Path(csv_path)
        self.cache_dir = Path(cache_dir)
        self._corpus: Optional[List[Dict]] = None
        self._cache_path = self.cache_dir / "mtsamples_bone_corpus.json"

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(text: str, max_chars: int = 2000) -> str:
        """Remove non-ASCII, collapse whitespace, truncate."""
        text = re.sub(r"[^\x00-\x7F]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]

    @staticmethod
    def _infer_label_affinity(text: str) -> int:
        """
        Infer the most likely bone-health label from note content.

        Returns 0 (Normal), 1 (Osteopenia), or 2 (Osteoporosis).
        """
        text_lower = text.lower()
        scores = {lbl: 0 for lbl in range(3)}
        for lbl, keywords in _LABEL_KEYWORD_SETS.items():
            for kw in keywords:
                if kw in text_lower:
                    scores[lbl] += 1
        # Default to osteopenia (1) if no match — mid-range
        return max(scores, key=lambda k: (scores[k], k == 1))

    @staticmethod
    def _match_specialty(specialty: str) -> bool:
        """Check if a specialty string matches any relevant specialty."""
        if not isinstance(specialty, str):
            return False
        spec_lower = specialty.lower()
        return any(rel.lower() in spec_lower for rel in RELEVANT_SPECIALTIES)

    @staticmethod
    def _bone_score(text: str) -> float:
        """Return fraction of bone keywords present in text."""
        text_lower = text.lower()
        hits = sum(1 for kw in BONE_KEYWORDS if kw in text_lower)
        return hits / len(BONE_KEYWORDS)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_and_filter(self, min_length: int = 100) -> List[Dict]:
        """
        Load and filter MTSamples for bone-relevant notes.

        Checks disk cache first. Filtered corpus has at least one
        bone keyword match.

        Parameters
        ----------
        min_length : int
            Minimum character length for a note to be included.

        Returns
        -------
        List[Dict]
            Each dict: {id, specialty, text, bone_score, label_affinity}.
        """
        # Return in-memory cache if available
        if self._corpus is not None:
            return self._corpus

        # Check disk cache
        if self._cache_path.exists():
            try:
                with open(self._cache_path, "r", encoding="utf-8") as f:
                    self._corpus = json.load(f)
                logger.info(
                    "Loaded MTSamples corpus from cache: %d records",
                    len(self._corpus),
                )
                return self._corpus
            except Exception as exc:
                logger.warning("Cache read failed: %s — reprocessing", exc)

        # Load CSV
        if not self.csv_path.exists():
            raise FileNotFoundError(f"MTSamples CSV not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path)
        logger.info("MTSamples raw rows: %d", len(df))

        # Drop rows with missing transcription
        df = df.dropna(subset=["transcription"])
        df["transcription"] = df["transcription"].astype(str)

        # Filter by specialty
        spec_col = None
        for c in df.columns:
            if "special" in c.lower():
                spec_col = c
                break
        if spec_col:
            mask = df[spec_col].apply(self._match_specialty)
            df = df[mask].reset_index(drop=True)
        logger.info("After specialty filter: %d rows", len(df))

        # Build corpus
        records: List[Dict] = []
        for idx, row in df.iterrows():
            text_raw = str(row.get("transcription", ""))
            if len(text_raw) < min_length:
                continue
            text_clean = self._clean_text(text_raw)
            bone_sc = self._bone_score(text_clean)
            if bone_sc <= 0:
                continue   # must have at least one keyword

            specialty = str(row.get(spec_col, "")) if spec_col else "Unknown"
            label_aff = self._infer_label_affinity(text_clean)

            records.append({
                "id":             idx,
                "specialty":      specialty,
                "text":           text_clean,
                "bone_score":     round(bone_sc, 4),
                "label_affinity": label_aff,
            })

        logger.info("Bone-relevant notes found: %d", len(records))

        # Save to cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with open(self._cache_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        logger.info("Saved corpus to %s", self._cache_path)

        self._corpus = records
        return records

    def get_stats(self) -> Dict:
        """Return statistics about the filtered corpus."""
        corpus = self.load_and_filter()
        stats: Dict = {
            "total": len(corpus),
            "by_label": {0: 0, 1: 0, 2: 0},
            "by_specialty": {},
        }
        for rec in corpus:
            stats["by_label"][rec["label_affinity"]] += 1
            spec = rec["specialty"]
            stats["by_specialty"][spec] = stats["by_specialty"].get(spec, 0) + 1
        return stats
