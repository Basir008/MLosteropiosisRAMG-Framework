"""
text_dataset.py

Pre-computes and caches BM25-retrieved clinical text for every patient
in the Mendeley dataset.  Run ONCE before training:

    python -m data.text_dataset [--config config.yaml] [--rebuild]

Outputs
-------
cache/patient_texts.json
    Dict keyed by patient_id (str).  Each value:
        text    : str  — concatenated retrieved note (≤512 chars)
        sources : list — lightweight metadata per retrieved document
        label   : int  — patient class (0/1/2)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.bm25_retriever import BM25ClinicalRetriever
from data.mtsamples_processor import MTSamplesProcessor


class ClinicalTextCache:
    """
    Builds and loads the pre-computed patient-to-text mapping.

    Attributes
    ----------
    config : dict
        Full YAML configuration loaded from ``config_path``.
    cache_path : Path
        Location of ``patient_texts.json``.
    """

    def __init__(self, config_path: str = "config.yaml") -> None:
        with open(config_path, encoding="utf-8") as fh:
            self.config: Dict = yaml.safe_load(fh)
        self.cache_path = (
            Path(self.config["paths"]["cache_dir"]) / "patient_texts.json"
        )

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build_cache(self, force_rebuild: bool = False) -> None:
        """
        Build the patient text cache.

        Parameters
        ----------
        force_rebuild:
            When True, overwrite an existing cache.  Defaults to False.
        """
        if self.cache_path.exists() and not force_rebuild:
            print(f"Text cache already exists at {self.cache_path}")
            print("Pass force_rebuild=True to regenerate.")
            return

        cfg = self.config["paths"]

        # ── Step 1: MTSamples corpus ───────────────────────────────────
        print("Step 1/3: Processing MTSamples corpus …")
        mtsamples_csv = cfg.get("mtsamples_csv", "data/mtsamples.csv")
        bone_cache = str(
            Path(cfg["cache_dir"]) / "mtsamples_bone.json"
        )
        processor = MTSamplesProcessor(
            mtsamples_path=mtsamples_csv,
            cache_path=bone_cache,
        )
        corpus = processor.load_and_filter()
        print(f"  Corpus stats: {processor.get_stats()}")
        if not corpus:
            raise RuntimeError(
                "MTSamples corpus is empty after filtering.  "
                "Verify that mtsamples_csv path is correct and that "
                "the CSV contains bone-relevant specialties."
            )

        # ── Step 2: BM25 index ─────────────────────────────────────────
        print("Step 2/3: Building BM25 index …")
        bm25_cache = str(Path(cfg["cache_dir"]) / "bm25_index.pkl")
        retriever = BM25ClinicalRetriever(corpus=corpus, index_cache=bm25_cache)

        # ── Step 3: Retrieve text for every patient ────────────────────
        print("Step 3/3: Retrieving text for all patients …")
        df = pd.read_csv(cfg["data_csv"])

        patient_texts: Dict[str, Dict] = {}
        failed: List[str] = []

        for row_idx, row in tqdm(df.iterrows(), total=len(df), desc="BM25 retrieval"):
            patient_id = str(row.get("patient_id", row_idx))
            label = int(row["label"])

            clinical_row = {
                "age":             float(row.get("age", 60)),
                "gender":          float(row.get("gender", 0)),
                "diabetes":        int(row.get("diabetes", 0)),
                "thyroidism":      int(row.get("thyroidism", 0)),
                "fracture_history":int(row.get("fracture_history", 0)),
                "smoking":         int(row.get("smoking", 0)),
                "alcohol":         int(row.get("alcohol", 0)),
                "bmi":             float(row.get("bmi", 25)),
                "vitamin_d":       float(row.get("vitamin_d", 30)),
                "calcium_intake":  float(row.get("calcium_intake", 1000)),
            }

            try:
                retrieved_text = retriever.retrieve_and_concat(
                    clinical_row=clinical_row,
                    label=label,
                    top_k=3,
                    max_chars=512,
                )
                sources = retriever.retrieval_meta(clinical_row, label, top_k=3)
                patient_texts[patient_id] = {
                    "text": retrieved_text,
                    "sources": sources,
                    "label": label,
                }
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{patient_id}: {exc}")
                patient_texts[patient_id] = {
                    "text": "Bone density evaluation. Musculoskeletal assessment.",
                    "sources": [],
                    "label": label,
                }

        # ── Persist ────────────────────────────────────────────────────
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("w", encoding="utf-8") as fh:
            json.dump(patient_texts, fh, indent=2)
        print(f"\nCache saved: {len(patient_texts):,} patients → {self.cache_path}")

        if failed:
            fail_path = Path(cfg["cache_dir"]) / "failed_texts.txt"
            fail_path.write_text("\n".join(failed), encoding="utf-8")
            print(f"Failed retrievals: {len(failed)}  (logged → {fail_path})")

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_cache(self) -> Dict[str, Dict]:
        """
        Load the pre-computed patient text mapping.

        Raises
        ------
        FileNotFoundError
            When the cache does not exist.  Run ``build_cache()`` first.
        """
        if not self.cache_path.exists():
            raise FileNotFoundError(
                f"Text cache not found at {self.cache_path}.  "
                "Run:  python -m data.text_dataset"
            )
        with self.cache_path.open(encoding="utf-8") as fh:
            return json.load(fh)


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre-compute BM25-retrieved clinical text for all patients."
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to config.yaml (default: config.yaml)"
    )
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Force rebuild even if cache already exists."
    )
    args = parser.parse_args()

    cache = ClinicalTextCache(config_path=args.config)
    cache.build_cache(force_rebuild=args.rebuild)

    data = cache.load_cache()
    print(f"\nCache verified: {len(data):,} entries")

    sample_key = next(iter(data))
    sample = data[sample_key]
    print(f"\nSample patient {sample_key!r}:")
    print(f"  Label  : {sample['label']}")
    print(f"  Text   : {sample['text'][:250]} …")
    print(f"  Sources: {sample['sources']}")
