"""
Ontology-grounded reasoning trace generator.

Produces human-readable clinical reasoning explanations
by tracing the active edges in a patient's knowledge graph
and mapping them to SNOMED/RadLex/LOINC concepts.
"""

import logging
from typing import Dict, List, Optional

import torch
from torch_geometric.data import Data

from data.kg_builder import (
    NODE_REGISTRY,
    RELATION_TYPES,
    compute_frax_score,
    N_NODES,
)

logger = logging.getLogger(__name__)

LABEL_NAMES = {0: "Normal BMD", 1: "Osteopenia", 2: "Osteoporosis"}

# Reverse-lookup for relation types
_REL_ID_TO_NAME = {v: k for k, v in RELATION_TYPES.items()}

# Human-readable relation descriptions
_REL_DESCRIPTIONS: Dict[str, str] = {
    "hasRiskFactor":      "has a risk factor of",
    "indicatesCondition": "indicates",
    "isA":                "is a type of",
    "hasMeasurement":     "has measurement",
    "partOf":             "is part of",
    "worsenedBy":         "is worsened by",
    "contraindicated":    "is contraindicated with",
    "isSubtypeOf":        "is a subtype of",
    "causedBy":           "is caused by",
    "hasLocation":        "is located in",
    "associatedWith":     "is associated with",
    "progressesTo":       "may progress to",
}


class OntologyTraceGenerator:
    """
    Generates natural-language reasoning traces from patient KG edges.

    For each active edge (weight > threshold), produces a sentence
    linking the source concept → relation → target concept.
    """

    def __init__(
        self,
        weight_threshold: float = 0.3,
        max_trace_sentences: int = 8,
    ) -> None:
        """
        Parameters
        ----------
        weight_threshold : float
            Minimum edge weight to include in trace.
        max_trace_sentences : int
            Maximum number of sentences in the trace.
        """
        self.weight_threshold    = weight_threshold
        self.max_trace_sentences = max_trace_sentences

    def generate_trace(
        self,
        kg_data: Data,
        row: dict,
        predicted_label: int,
        confidence: float,
    ) -> str:
        """
        Generate a clinical reasoning trace from a patient KG.

        Parameters
        ----------
        kg_data : torch_geometric.data.Data
            Patient-specific graph from build_patient_graph.
        row : dict
            Patient clinical features.
        predicted_label : int
            Model prediction (0/1/2).
        confidence : float
            Prediction confidence (0-1).

        Returns
        -------
        str
            Multi-sentence clinical reasoning narrative.
        """
        sentences: List[str] = []

        # Opening sentence
        pred_name = LABEL_NAMES.get(predicted_label, "unknown")
        sentences.append(
            f"The model predicts {pred_name} with {confidence*100:.1f}% confidence."
        )

        # FRAX risk
        frax = float(kg_data.frax_score[0]) if hasattr(kg_data, "frax_score") else compute_frax_score(row)
        if frax > 20:
            sentences.append(
                f"FRAX-derived 10-year fracture risk is estimated at {frax:.1f}% (high risk)."
            )
        elif frax > 10:
            sentences.append(
                f"FRAX risk score is {frax:.1f}% (moderate risk)."
            )

        # Trace edges from patient node (node 0)
        edge_index  = kg_data.edge_index   # (2, E)
        edge_type   = kg_data.edge_type    # (E,)
        edge_weight = kg_data.edge_weight  # (E,)

        patient_edges = []
        for e_idx in range(edge_index.shape[1]):
            src = int(edge_index[0, e_idx])
            dst = int(edge_index[1, e_idx])
            rel = int(edge_type[e_idx])
            wt  = float(edge_weight[e_idx])
            if src == 0 and wt >= self.weight_threshold:
                patient_edges.append((src, dst, rel, wt))

        # Sort by weight descending
        patient_edges.sort(key=lambda x: x[3], reverse=True)

        added = 0
        for src, dst, rel, wt in patient_edges:
            if added >= self.max_trace_sentences - 2:
                break
            src_name = NODE_REGISTRY.get(src, {}).get("name", f"node_{src}")
            dst_name = NODE_REGISTRY.get(dst, {}).get("name", f"node_{dst}")
            rel_name = _REL_ID_TO_NAME.get(rel, "relates to")
            rel_desc = _REL_DESCRIPTIONS.get(rel_name, rel_name)

            sent = (
                f"The '{src_name}' node {rel_desc} '{dst_name}' "
                f"(edge weight: {wt:.2f})."
            )
            sentences.append(sent)
            added += 1

        # Clinical feature summary
        clinical_notes = self._clinical_summary(row)
        if clinical_notes:
            sentences.append("Key clinical indicators: " + clinical_notes)

        return " ".join(sentences)

    def _clinical_summary(self, row: dict) -> str:
        """Summarise key clinical values for the trace."""
        notes: List[str] = []
        try:
            vit_d = float(row.get("vitamin_d", 30) or 30)
            if vit_d < 20:
                notes.append(f"low vitamin D ({vit_d:.0f} ng/mL)")
            calcium = float(row.get("calcium_intake", 1000) or 1000)
            if calcium < 1000:
                notes.append(f"insufficient calcium intake ({calcium:.0f} mg/day)")
            if float(row.get("fracture_history", 0) or 0) > 0.5:
                notes.append("prior fracture history")
            if float(row.get("diabetes", 0) or 0) > 0.5:
                notes.append("diabetes mellitus")
            age = float(row.get("age", 60) or 60)
            if age > 70:
                notes.append(f"advanced age ({int(age)} years)")
        except Exception:
            pass
        return ", ".join(notes) + "." if notes else ""

    def generate_batch_traces(
        self,
        kg_data_list: List[Data],
        rows: List[dict],
        predicted_labels: List[int],
        confidences: List[float],
    ) -> List[str]:
        """
        Generate traces for a list of patient cases.

        Parameters
        ----------
        kg_data_list : List[Data]
        rows : List[dict]
        predicted_labels : List[int]
        confidences : List[float]

        Returns
        -------
        List[str]
        """
        return [
            self.generate_trace(kg, row, pred, conf)
            for kg, row, pred, conf in zip(
                kg_data_list, rows, predicted_labels, confidences
            )
        ]
