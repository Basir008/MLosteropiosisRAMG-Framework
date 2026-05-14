"""
BM25-based clinical text retrieval for RAMG (Retrieval-Augmented
Multimodal Grounding).

Retrieves relevant MTSamples notes conditioned on patient features
and diagnostic class for DistilBERT input augmentation.
"""

import logging
import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi

from data.mtsamples_processor import LABEL_TO_SEARCH_TERMS

logger = logging.getLogger(__name__)

# 50-word stopwords list (medical-domain adapted)
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "may", "might", "can", "could",
    "this", "that", "these", "those", "it", "its", "he", "she", "they",
    "we", "you", "i", "not", "no", "nor", "so", "if", "as", "than",
    "then", "also", "both", "each", "about", "into", "through", "during",
    "before", "after", "above", "below", "between", "out", "up", "down",
}


# --------------------------------------------------------------------------- #
#  Tokenisation                                                                #
# --------------------------------------------------------------------------- #

def tokenize(text: str) -> List[str]:
    """
    Tokenise text for BM25 indexing.

    Lowercase, extract alphanumeric tokens, remove stopwords and
    single-character tokens.

    Parameters
    ----------
    text : str

    Returns
    -------
    List[str]
    """
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


# --------------------------------------------------------------------------- #
#  BM25ClinicalRetriever                                                       #
# --------------------------------------------------------------------------- #

class BM25ClinicalRetriever:
    """
    BM25Okapi-based retriever over MTSamples bone-relevant clinical notes.

    Supports label-filtered retrieval for scientific validity:
    when label_filter=True only notes with matching label_affinity
    are scored, preventing cross-class noise.
    """

    def __init__(self, corpus: List[Dict], index_cache: str) -> None:
        """
        Parameters
        ----------
        corpus : List[Dict]
            Filtered corpus from MTSamplesProcessor.load_and_filter().
        index_cache : str
            Path for saving/loading the BM25 index pickle.
        """
        self.corpus = corpus
        self.index_cache = Path(index_cache)
        self._index_by_label: Dict[int, BM25Okapi] = {}
        self._docs_by_label: Dict[int, List[Dict]] = {0: [], 1: [], 2: []}
        self._global_index: Optional[BM25Okapi] = None

        # Group documents by label affinity
        for doc in corpus:
            lbl = int(doc["label_affinity"])
            if lbl in self._docs_by_label:
                self._docs_by_label[lbl].append(doc)

        self._build_or_load_index()

    def _build_or_load_index(self) -> None:
        """Build BM25 indices or load from pickle cache."""
        if self.index_cache.exists():
            try:
                with open(self.index_cache, "rb") as f:
                    saved = pickle.load(f)
                self._index_by_label = saved["by_label"]
                self._global_index = saved["global"]
                logger.info("BM25 index loaded from cache: %s", self.index_cache)
                return
            except Exception as exc:
                logger.warning("BM25 cache load failed: %s — rebuilding", exc)

        logger.info("Building BM25 index for %d documents…", len(self.corpus))

        # Per-label indices
        for lbl, docs in self._docs_by_label.items():
            if docs:
                tokenized = [tokenize(d["text"]) for d in docs]
                self._index_by_label[lbl] = BM25Okapi(tokenized)

        # Global index (fallback)
        all_tokenized = [tokenize(d["text"]) for d in self.corpus]
        self._global_index = BM25Okapi(all_tokenized)

        # Save
        self.index_cache.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_cache, "wb") as f:
            pickle.dump(
                {"by_label": self._index_by_label, "global": self._global_index},
                f,
            )
        logger.info("BM25 index saved to %s", self.index_cache)

    # ------------------------------------------------------------------
    # Query construction
    # ------------------------------------------------------------------

    def build_query(self, row: dict, label: int) -> str:
        """
        Build a BM25 retrieval query from patient features and label.

        Label terms are repeated 2× for BM25 TF weighting boost.

        Parameters
        ----------
        row : dict
            Patient clinical features.
        label : int
            Predicted/true class (0/1/2).

        Returns
        -------
        str
        """
        parts: List[str] = []

        # Label-specific terms (doubled for boost)
        label_terms = LABEL_TO_SEARCH_TERMS.get(label, [])
        parts.extend(label_terms)
        parts.extend(label_terms)   # 2× boost

        # Demographics
        gender_val = float(row.get("gender", 0.5) or 0.5)
        gender_str = "female" if gender_val >= 0.5 else "male"
        age = float(row.get("age", 60) or 60)
        parts.append(f"{gender_str} patient age {int(age)}")

        # Menopause status
        if gender_val >= 0.5:
            men_age = float(row.get("menopause_age", 50) or 50)
            if men_age > 0:
                parts.append(f"postmenopausal menopause age {int(men_age)}")

        # Comorbidities
        if float(row.get("diabetes", 0) or 0) > 0.5:
            parts.append("diabetes mellitus type 2")
        if float(row.get("thyroidism", 0) or 0) > 0.5:
            parts.append("hyperthyroidism thyroid disease")
        if float(row.get("fracture_history", 0) or 0) > 0.5:
            parts.append("prior fracture fragility fracture history")
        if float(row.get("smoking", 0) or 0) > 0.5:
            parts.append("smoker tobacco use")

        # Vitamin D status
        vit_d = float(row.get("vitamin_d", 30) or 30)
        if vit_d < 12:
            parts.append("severe vitamin d deficiency")
        elif vit_d < 20:
            parts.append("vitamin d deficiency insufficient")
        else:
            parts.append("vitamin d sufficient")

        # BMI category
        bmi = float(row.get("bmi", 25) or 25)
        if bmi < 18.5:
            parts.append("underweight low bmi")
        elif bmi < 25:
            parts.append("normal weight bmi")
        elif bmi < 30:
            parts.append("overweight bmi")
        else:
            parts.append("obese obesity")

        return " ".join(parts)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        row: dict,
        label: int,
        top_k: int = 3,
        label_filter: bool = True,
    ) -> List[Dict]:
        """
        Retrieve top-k relevant clinical notes for a patient.

        Parameters
        ----------
        row : dict
        label : int
        top_k : int
        label_filter : bool
            If True, score only notes with matching label_affinity.

        Returns
        -------
        List[Dict] — top_k dicts from corpus, with 'retrieval_score' key.
        """
        query = self.build_query(row, label)
        query_tokens = tokenize(query)

        if label_filter and label in self._index_by_label:
            docs = self._docs_by_label[label]
            index = self._index_by_label[label]
            if len(docs) < top_k:
                # Fallback to global
                docs = self.corpus
                index = self._global_index
        else:
            docs = self.corpus
            index = self._global_index

        if not docs or index is None:
            return []

        scores = index.get_scores(query_tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        results = []
        for i, score in ranked[:top_k]:
            if i < len(docs):
                record = dict(docs[i])
                record["retrieval_score"] = float(score)
                results.append(record)

        return results

    def retrieve_and_concat(
        self,
        row: dict,
        label: int,
        top_k: int = 3,
        max_chars: int = 450,
    ) -> str:
        """
        Retrieve top-k notes and concatenate into a single string.

        Parameters
        ----------
        row : dict
        label : int
        top_k : int
        max_chars : int
            Total character budget for the concatenated output.

        Returns
        -------
        str
            Notes joined with ' [SEP] ', truncated to max_chars total.
        """
        results = self.retrieve(row, label, top_k=top_k, label_filter=True)
        if not results:
            return ""

        per_note = max(max_chars // max(top_k, 1), 50)
        parts = []
        for rec in results:
            snippet = rec["text"][:per_note]
            parts.append(snippet)

        return " [SEP] ".join(parts)[:max_chars]
