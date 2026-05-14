"""
Patient-specific knowledge graph builder for the osteoporosis framework.

Constructs a 18-node, 12-relation PyTorch Geometric Data object per patient,
with continuous edge weights derived from clinical values.

Ontology references:
  SNOMED-CT: https://www.snomed.org/
  RadLex:    https://www.rsna.org/practice-tools/data-tools-and-standards/radlex-radiology-lexicon
  LOINC:     https://loinc.org/
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#  Graph constants                                                             #
# --------------------------------------------------------------------------- #

N_NODES     = 18
N_RELATIONS = 12
NODE_FEAT_DIM = 64

NODE_REGISTRY: Dict[int, Dict] = {
    0:  {"name": "Patient",              "uri": "LOCAL:PATIENT"},
    1:  {"name": "Osteoporosis",         "uri": "SNOMED:64859006"},
    2:  {"name": "Osteopenia",           "uri": "SNOMED:312894000"},
    3:  {"name": "NormalBMD",            "uri": "SNOMED:57952006"},
    4:  {"name": "HipFractureRisk",      "uri": "SNOMED:125605004"},
    5:  {"name": "VertFractureRisk",     "uri": "SNOMED:262965005"},
    6:  {"name": "Diabetes",             "uri": "SNOMED:73211009"},
    7:  {"name": "Hyperthyroidism",      "uri": "SNOMED:34010009"},
    8:  {"name": "VitaminDDeficiency",   "uri": "SNOMED:34713006"},
    9:  {"name": "CalciumInadequacy",    "uri": "SNOMED:5291005"},
    10: {"name": "FemurNeck",            "uri": "RadLex:RID49"},
    11: {"name": "TrabecularBone",       "uri": "RadLex:RID5729"},
    12: {"name": "CorticalBone",         "uri": "RadLex:RID28641"},
    13: {"name": "TScore_DXA",           "uri": "LOINC:48642-3"},
    14: {"name": "VitaminD_Lab",         "uri": "LOINC:1989-3"},
    15: {"name": "Calcium_Lab",          "uri": "LOINC:2160-0"},
    16: {"name": "FRAX_Risk",            "uri": "LOCAL:FRAX"},
    17: {"name": "AgingRisk",            "uri": "LOCAL:AGING"},
}

RELATION_TYPES: Dict[str, int] = {
    "hasRiskFactor":      0,
    "indicatesCondition": 1,
    "isA":                2,
    "hasMeasurement":     3,
    "partOf":             4,
    "worsenedBy":         5,
    "contraindicated":    6,
    "isSubtypeOf":        7,
    "causedBy":           8,
    "hasLocation":        9,
    "associatedWith":     10,
    "progressesTo":       11,
}


# --------------------------------------------------------------------------- #
#  FRAX score computation                                                      #
# --------------------------------------------------------------------------- #

def compute_frax_score(row: dict) -> float:
    """
    Compute a simplified FRAX-like 10-year fracture risk score (0–100).

    This is an approximation — full FRAX requires country-specific tables.
    Intended for use as a continuous KG node feature.

    Parameters
    ----------
    row : dict
        Patient clinical features dict.

    Returns
    -------
    float
        FRAX-like score in [0, 100]. Never NaN.
    """
    try:
        score = 0.0

        age = float(row.get("age", 60) or 60)
        if age > 50:
            score += min((age - 50) / 5.0, 8.0)   # up to 8 pts for age

        # Female sex
        gender = float(row.get("gender", 0.5) or 0.5)
        if gender >= 0.5:   # encoded as 1.0 = female
            score += 3.0

        # Low BMI (< 19 = high risk)
        bmi = float(row.get("bmi", 25) or 25)
        if bmi < 19:
            score += 4.0
        elif bmi < 22:
            score += 2.0

        # Prior fracture
        if float(row.get("fracture_history", 0) or 0) > 0.5:
            score += 7.0

        # Smoking
        if float(row.get("smoking", 0) or 0) > 0.5:
            score += 2.0

        # Alcohol
        if float(row.get("alcohol", 0) or 0) > 0.5:
            score += 1.5

        # Diabetes
        if float(row.get("diabetes", 0) or 0) > 0.5:
            score += 2.0

        # Thyroid disorder
        if float(row.get("thyroidism", 0) or 0) > 0.5:
            score += 2.0

        # T-score contribution
        t = float(row.get("t_score", 0) or 0)
        if t < -2.5:
            score += 6.0
        elif t < -1.0:
            score += 3.0

        # Vitamin D deficiency
        vit_d = float(row.get("vitamin_d", 30) or 30)
        if vit_d < 12:
            score += 2.0
        elif vit_d < 20:
            score += 1.0

        return float(np.clip(score, 0, 100))
    except Exception:
        return 10.0   # safe fallback


# --------------------------------------------------------------------------- #
#  Continuous edge weight                                                      #
# --------------------------------------------------------------------------- #

def sigmoid_weight(
    value: float,
    threshold: float,
    direction: str = "low_is_risk",
    steepness: float = 0.3,
) -> float:
    """
    Map a clinical value to a continuous edge weight in [0.01, 0.99].

    Parameters
    ----------
    value : float
    threshold : float
    direction : str
        'low_is_risk'  — weight→1 as value decreases below threshold.
        'high_is_risk' — weight→1 as value increases above threshold.
    steepness : float
        Controls sigmoid steepness (higher = sharper transition).

    Returns
    -------
    float in [0.01, 0.99].
    """
    try:
        diff = (threshold - value) if direction == "low_is_risk" else (value - threshold)
        w = 1.0 / (1.0 + np.exp(-steepness * diff))
        return float(np.clip(w, 0.01, 0.99))
    except Exception:
        return 0.5


# --------------------------------------------------------------------------- #
#  Node embedding cache                                                        #
# --------------------------------------------------------------------------- #

_node_embedding_cache: Optional[np.ndarray] = None


def _get_node_embeddings(cache_dir: Optional[str] = None) -> np.ndarray:
    """
    Load or generate deterministic node embeddings for non-patient nodes.

    Parameters
    ----------
    cache_dir : Optional[str]
        If provided, loads/saves from cache_dir/node_embeddings.npy.

    Returns
    -------
    np.ndarray, shape (N_NODES, NODE_FEAT_DIM).
    """
    global _node_embedding_cache
    if _node_embedding_cache is not None:
        return _node_embedding_cache

    if cache_dir is not None:
        emb_path = Path(cache_dir) / "node_embeddings.npy"
        if emb_path.exists():
            try:
                embs = np.load(emb_path)
                if embs.shape == (N_NODES, NODE_FEAT_DIM):
                    _node_embedding_cache = embs
                    return embs
            except Exception:
                pass

    # Generate deterministic embeddings per node index
    embs = np.zeros((N_NODES, NODE_FEAT_DIM), dtype=np.float32)
    for i in range(N_NODES):
        rng = np.random.default_rng(seed=i)
        embs[i] = rng.standard_normal(NODE_FEAT_DIM).astype(np.float32)

    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.save(Path(cache_dir) / "node_embeddings.npy", embs)

    _node_embedding_cache = embs
    return embs


# --------------------------------------------------------------------------- #
#  Main graph builder                                                          #
# --------------------------------------------------------------------------- #

def build_patient_graph(
    row: dict,
    cache_dir: Optional[str] = None,
) -> Data:
    """
    Construct a patient-specific knowledge graph as a PyG Data object.

    Parameters
    ----------
    row : dict
        Patient clinical features. Keys: age, gender, bmi, t_score,
        vitamin_d, calcium_intake, diabetes, thyroidism,
        fracture_history, smoking, alcohol, menopause_age.
    cache_dir : Optional[str]
        Directory for node embedding cache.

    Returns
    -------
    torch_geometric.data.Data with:
        x           : (18, 64) node features
        edge_index  : (2, E) long
        edge_type   : (E,) long
        edge_weight : (E,) float
        num_nodes   : 18
        frax_score  : (1,) float tensor
    """
    R = RELATION_TYPES

    # Clinical values (safe extraction)
    def _f(key: str, default: float = 0.0) -> float:
        try:
            v = row.get(key, default)
            return float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else default
        except Exception:
            return default

    age    = _f("age", 60.0)
    gender = _f("gender", 0.5)
    bmi    = _f("bmi", 25.0)
    t_sc   = _f("t_score", -1.0)
    vit_d  = _f("vitamin_d", 25.0)
    calcium = _f("calcium_intake", 1000.0)
    diab   = _f("diabetes", 0.0)
    thyro  = _f("thyroidism", 0.0)
    frac   = _f("fracture_history", 0.0)
    smoke  = _f("smoking", 0.0)
    alco   = _f("alcohol", 0.0)
    men_age = _f("menopause_age", 50.0)

    frax = compute_frax_score(row)

    # ------------------------------------------------------------------ #
    #  Node features                                                       #
    # ------------------------------------------------------------------ #
    node_embs = _get_node_embeddings(cache_dir)
    x = node_embs.copy()   # (18, 64)

    # Patient node (idx 0): 16 clinical values zero-padded to 64
    patient_features = np.array([
        age / 100.0, gender, bmi / 50.0, t_sc / 4.0,
        vit_d / 80.0, calcium / 1500.0, diab, thyro,
        frac, smoke, alco, men_age / 60.0,
        frax / 100.0, float(age > 65), float(t_sc < -2.5), float(vit_d < 20),
    ], dtype=np.float32)
    x[0, :len(patient_features)] = patient_features

    # ------------------------------------------------------------------ #
    #  Edge construction                                                   #
    # ------------------------------------------------------------------ #
    edge_src: list = []
    edge_dst: list = []
    edge_rel: list = []
    edge_wt:  list = []

    def _add_edge(src: int, dst: int, rel: int, weight: float) -> None:
        edge_src.append(src)
        edge_dst.append(dst)
        edge_rel.append(rel)
        edge_wt.append(float(np.clip(weight, 0.01, 0.99)))

    # -------------------- Structural backbone edges -------------------- #
    # Osteoporosis isSubtypeOf Osteopenia
    _add_edge(1, 2, R["isSubtypeOf"], 1.0)
    # Osteopenia progressesTo Osteoporosis
    _add_edge(2, 1, R["progressesTo"], 0.8)
    # NormalBMD progressesTo Osteopenia
    _add_edge(3, 2, R["progressesTo"], 0.5)
    # FemurNeck partOf TrabecularBone
    _add_edge(10, 11, R["partOf"], 0.9)
    # TrabecularBone associatedWith CorticalBone
    _add_edge(11, 12, R["associatedWith"], 0.7)
    # HipFractureRisk associatedWith VertFractureRisk
    _add_edge(4, 5, R["associatedWith"], 0.6)

    # Lab nodes hasMeasurement Patient
    for lab_node in [13, 14, 15]:
        _add_edge(lab_node, 0, R["hasMeasurement"], 1.0)

    # Patient hasLocation anatomical sites
    for site_node in [10, 11, 12]:
        _add_edge(0, site_node, R["hasLocation"], 0.9)

    # -------------------- Conditional edges with weights --------------- #

    # T-score → indicatesCondition
    if t_sc < -2.5:
        w = sigmoid_weight(t_sc, -2.5, "low_is_risk", steepness=1.5)
        _add_edge(0, 1, R["indicatesCondition"], w)
    elif t_sc < -1.0:
        w = sigmoid_weight(t_sc, -1.0, "low_is_risk", steepness=1.5)
        _add_edge(0, 2, R["indicatesCondition"], w)
    else:
        w = sigmoid_weight(t_sc, 0.0, "high_is_risk", steepness=1.0)
        _add_edge(0, 3, R["indicatesCondition"], w)

    # FRAX → hasMeasurement FRAX_Risk
    frax_w = float(np.clip(frax / 100.0, 0.01, 0.99))
    _add_edge(0, 16, R["hasMeasurement"], frax_w)
    if frax > 15:
        _add_edge(16, 4, R["hasRiskFactor"], sigmoid_weight(frax, 15, "high_is_risk"))

    # Vitamin D deficiency
    if vit_d < 20:
        w = sigmoid_weight(vit_d, 20, "low_is_risk")
        _add_edge(0, 8, R["hasRiskFactor"], w)
        _add_edge(8, 14, R["hasMeasurement"], w)

    # Calcium inadequacy
    if calcium < 1000:
        w = sigmoid_weight(calcium, 1000, "low_is_risk")
        _add_edge(0, 9, R["hasRiskFactor"], w)
        _add_edge(9, 15, R["hasMeasurement"], w)

    # Diabetes
    if diab > 0.5:
        _add_edge(0, 6, R["hasRiskFactor"], 0.85)
        _add_edge(6, 1, R["worsenedBy"], 0.6)

    # Thyroidism
    if thyro > 0.5:
        _add_edge(0, 7, R["hasRiskFactor"], 0.80)
        _add_edge(7, 1, R["worsenedBy"], 0.55)

    # Fracture history → indicates fracture risk
    if frac > 0.5:
        _add_edge(0, 4, R["indicatesCondition"], 0.95)
        _add_edge(0, 5, R["indicatesCondition"], 0.75)

    # Aging risk
    if age > 65:
        w = sigmoid_weight(age, 65, "high_is_risk")
        _add_edge(0, 17, R["hasRiskFactor"], w)
        _add_edge(17, 1, R["worsenedBy"], 0.5)

    # ------------------------------------------------------------------ #
    #  Build tensors                                                       #
    # ------------------------------------------------------------------ #
    x_tensor     = torch.tensor(x, dtype=torch.float32)
    edge_index   = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_type    = torch.tensor(edge_rel, dtype=torch.long)
    edge_weight  = torch.tensor(edge_wt, dtype=torch.float32)

    return Data(
        x=x_tensor,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_weight=edge_weight,
        num_nodes=N_NODES,
        frax_score=torch.tensor([frax], dtype=torch.float32),
    )
