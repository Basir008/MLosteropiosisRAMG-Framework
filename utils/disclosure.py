"""
Scientific disclosure management.

Centralises disclosure statements about data provenance, intended use,
and methodological limitations. These are attached to all result outputs
for journal transparency requirements.
"""

from typing import Dict


# Standard disclosure statements (matched from config)
_DEFAULT_DISCLOSURES: Dict[str, str] = {
    "ground_truth": (
        "Ground truth T-scores are derived from QUS (Quantitative Ultrasound) "
        "measurements, not DXA (dual-energy X-ray absorptiometry) gold standard. "
        "Clinical validation against DXA is required before clinical deployment."
    ),
    "intended_use": (
        "This system is intended as a screening tool only and does NOT replace "
        "clinical diagnosis by a qualified radiologist or physician."
    ),
    "synthetic_features": (
        "A portion of training samples (folder-organised datasets) use statistically "
        "grounded synthetic clinical features generated from published population "
        "statistics. These samples are down-weighted in the regression loss."
    ),
    "ramg_note": (
        "Clinical text context is generated via Retrieval-Augmented Multimodal "
        "Grounding (RAMG) using MTSamples notes conditioned on diagnostic class. "
        "This is condition-level context augmentation, NOT patient-matched EHR data."
    ),
    "frax_note": (
        "FRAX scores used as KG node features are computed via a simplified "
        "algorithm without country-specific lookup tables. Values are relative "
        "risk indicators, not absolute 10-year fracture probability estimates."
    ),
}

_INFERENCE_DISCLAIMER = (
    "\n"
    "=" * 60 + "\n"
    "IMPORTANT DISCLOSURES:\n"
    "  1. This is a SCREENING tool — not a diagnostic replacement.\n"
    "  2. T-score estimates are derived from X-ray radiography, not DXA.\n"
    "  3. Consult a qualified radiologist for clinical decisions.\n"
    "  4. Uncertainty bounds reflect model uncertainty only;\n"
    "     inter-rater and measurement uncertainty are not included.\n"
    + "=" * 60
)


def add_disclosures(results: dict) -> dict:
    """
    Add all scientific disclosures to a results dictionary.

    Parameters
    ----------
    results : dict
        Any result dict (metrics, evaluation outputs, etc.).

    Returns
    -------
    dict
        Input dict with a 'disclosures' key added.
    """
    results["disclosures"] = dict(_DEFAULT_DISCLOSURES)
    return results


def get_disclaimer_string() -> str:
    """
    Return the inference disclaimer string for CLI/notebook output.

    Returns
    -------
    str
    """
    return _INFERENCE_DISCLAIMER
