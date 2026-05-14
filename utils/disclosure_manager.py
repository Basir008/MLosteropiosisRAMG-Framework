"""
disclosure_manager.py

Centralised scientific disclosure management for the osteoporosis
classification pipeline.

Every output from this system (inference JSON, evaluation reports,
XAI traces, paper tables) should include the relevant disclosures to
satisfy EQUATOR/TRIPOD-AI reporting standards and to be transparent
about the limitations of the dataset and methodology.

Key disclosures
---------------
1. Ground truth T-scores are from QUS, not DXA.
2. Clinical features for non-Mendeley samples are synthetic.
3. Retrieved clinical texts are from a public corpus (MTSamples),
   not patient-matched EHR records.
4. The system is a screening tool, not a diagnostic replacement.
"""

from __future__ import annotations

from typing import Any, Dict


# ---------------------------------------------------------------------------
# Canonical disclosure statements
# ---------------------------------------------------------------------------

DISCLOSURES: Dict[str, str] = {
    "ground_truth": (
        "DISCLOSURE: Ground truth T-scores used for model training and "
        "evaluation are derived from Quantitative Ultrasound (QUS), not "
        "Dual-energy X-ray Absorptiometry (DXA).  QUS is a validated "
        "surrogate measure of bone mineral density widely used in primary-care "
        "screening (Njeh et al., 2001; Krieg et al., 2008).  "
        "Performance metrics should be interpreted relative to QUS-derived "
        "labels and may differ from DXA-referenced benchmarks."
    ),
    "synthetic_clinical": (
        "NOTE: Clinical features (age, BMI, vitamin D, calcium intake, etc.) "
        "for samples from the Kaggle multi-class and binary datasets are "
        "synthetic, generated from published population-level statistics per "
        "osteoporosis class (Kanis et al., 2013; Looker et al., 2012).  "
        "The boolean column 'has_clinical_features' indicates real vs. "
        "synthetic data.  This is disclosed per EQUATOR/TRIPOD-AI guidelines."
    ),
    "ramg": (
        "NOTE: Retrieved clinical texts are bone-relevant notes from the "
        "publicly available MTSamples clinical corpus (mtsamples.com), "
        "retrieved by BM25 conditioned on the patient's class and clinical "
        "feature profile.  These are not the patient's own EHR records.  "
        "RAMG is a clinical context augmentation mechanism, not a "
        "patient-specific retrieval system."
    ),
    "screening_intent": (
        "INTENDED USE: This system is designed as a cost-effective screening "
        "tool for bone density assessment in resource-limited settings where "
        "DXA is unavailable.  Positive screening results should be confirmed "
        "by DXA before any clinical decision-making.  The classification "
        "threshold for Osteoporosis is set at 0.35 (vs. 0.50 default) to "
        "maximise sensitivity and minimise false negatives, accepting a "
        "higher false-positive rate appropriate for screening.  "
        "This system does not replace DXA-based diagnosis per WHO/IOF "
        "clinical guidelines."
    ),
    "frax_node": (
        "NOTE: The FRAX score included as a knowledge-graph node is computed "
        "using a simplified validated algorithm (Kanis et al., 2008).  "
        "The full FRAX calculation requires country-specific tables that are "
        "not available for all dataset subjects.  The simplified score serves "
        "as a structured clinical risk feature rather than a clinical tool."
    ),
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def add_disclosure_to_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Append all DISCLOSURES to a results dictionary in-place and return it.

    Parameters
    ----------
    results : dict   Any metrics / output dict.

    Returns
    -------
    dict with a 'disclosures' key added.
    """
    results["disclosures"] = DISCLOSURES
    return results


def get_inference_disclaimer() -> str:
    """
    Return a formatted multi-line disclaimer string for inclusion in
    every inference output (JSON, CLI output, API response).

    Returns
    -------
    str — formatted disclaimer block
    """
    sep = "=" * 60
    return (
        f"\n{sep}\n"
        f"CLINICAL DISCLAIMER\n"
        f"{sep}\n"
        f"{DISCLOSURES['ground_truth']}\n\n"
        f"{DISCLOSURES['screening_intent']}\n"
        f"{sep}"
    )


def get_screening_sensitivity_threshold() -> float:
    """
    Return the classification threshold optimised for screening use.

    The default softmax threshold is 0.50.  For Osteoporosis screening,
    a threshold of 0.35 is used to maximise sensitivity (minimise false
    negatives), because the clinical cost of missing a true-positive
    (undetected osteoporosis leading to unprotected fracture risk) far
    exceeds the cost of a false-positive (unnecessary DXA referral).

    Returns
    -------
    float — 0.35
    """
    return 0.35


def get_disclosure(key: str) -> str:
    """
    Return a single disclosure statement by key.

    Parameters
    ----------
    key : str   One of: 'ground_truth', 'synthetic_clinical',
                'ramg', 'screening_intent', 'frax_node'.

    Returns
    -------
    str — disclosure statement, or a warning if key not found.
    """
    return DISCLOSURES.get(
        key,
        f"[disclosure_manager] Unknown disclosure key: {key!r}",
    )


def format_paper_disclosure_section() -> str:
    """
    Format all disclosures as a single Limitations / Disclosures
    section suitable for inclusion in a manuscript.

    Returns
    -------
    str — ready-to-paste text block
    """
    lines = ["## Limitations and Disclosures\n"]
    for title, text in DISCLOSURES.items():
        lines.append(f"**{title.replace('_', ' ').title()}**")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)
