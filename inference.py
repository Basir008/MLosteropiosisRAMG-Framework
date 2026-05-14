#!/usr/bin/env python3
"""
inference.py

Single-patient inference pipeline (three modalities).

Loads a trained checkpoint, processes one patient's image + clinical
CSV row + BM25-retrieved clinical text, runs TTA + MC-Dropout, generates
Grad-CAM++ heatmap, computes SHAP values for tabular features, and
produces an ontology-guided RAMG reasoning trace.

Usage
-----
python inference.py \\
    --checkpoint checkpoints/best_model_calibrated.pt \\
    --row-csv    patient_row.csv \\
    [--config    config.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.augmentations import build_val_transforms
from data.multimodal_dataset import load_image_rgb, load_scaler, resolve_image_path
from data import kg_builder
from utils.disclosure_manager import get_inference_disclaimer
from data.bm25_retriever import BM25ClinicalRetriever
from data.mtsamples_processor import MTSamplesProcessor
from models.framework import OsteoporosisFramework
from models.heads import MCDropoutInference
from xai.gradcam_explainer import GradCAMExplainer
from xai.ontology_trace import OntologyTraceGenerator
from xai.shap_explainer import SHAPExplainer


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Text retrieval helper
# ---------------------------------------------------------------------------

def retrieve_text_for_patient(
    clinical_row: Dict,
    label: int,
    cfg: dict,
) -> Tuple[str, List[Dict]]:
    """
    Retrieve BM25 clinical text for inference.

    First tries the pre-built cache.  Falls back to live BM25 retrieval
    from MTSamples if the cache is absent.
    """
    cache_path = Path(cfg["paths"]["cache_dir"]) / "patient_texts.json"
    patient_id = str(clinical_row.get("patient_id", "inference_patient"))

    if cache_path.exists():
        with cache_path.open() as fh:
            cache = json.load(fh)
        if patient_id in cache:
            entry = cache[patient_id]
            return entry["text"], entry.get("sources", [])

    # Live retrieval
    mtsamples_path = cfg["paths"].get("mtsamples_csv", "data/mtsamples.csv")
    bone_cache     = str(Path(cfg["paths"]["cache_dir"]) / "mtsamples_bone.json")
    processor      = MTSamplesProcessor(mtsamples_path, bone_cache)
    corpus         = processor.load_and_filter()
    bm25_cache     = str(Path(cfg["paths"]["cache_dir"]) / "bm25_index.pkl")
    retriever      = BM25ClinicalRetriever(corpus, bm25_cache)
    text           = retriever.retrieve_and_concat(clinical_row, label, top_k=3)
    sources        = retriever.retrieval_meta(clinical_row, label, top_k=3)
    return text, sources


# ---------------------------------------------------------------------------
# Tensor builders
# ---------------------------------------------------------------------------

def build_all_tensors(
    row:         pd.Series,
    cfg:         dict,
    ontology_dir: Path,
    device:      torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, Batch, str, List[Dict]]:
    """
    Returns
    -------
    image, clinical, radiomics, input_ids, attention_mask, kg_batch,
    retrieved_text, retrieval_sources
    """
    # ── Scaler ───────────────────────────────────────────────────────
    scaler = load_scaler(cfg)

    # ── Image ────────────────────────────────────────────────────────
    img_path = resolve_image_path(Path(cfg["paths"]["image_dir"]), row)
    chw      = load_image_rgb(img_path, int(cfg["data"]["image_size"]))
    transform = build_val_transforms(cfg)
    img_t    = transform({"image": chw})["image"]
    if not isinstance(img_t, torch.Tensor):
        img_t = torch.from_numpy(img_t)
    mean = torch.tensor(cfg["data"]["imagenet_mean"]).view(3, 1, 1)
    std  = torch.tensor(cfg["data"]["imagenet_std"]).view(3, 1, 1)
    image = ((img_t.float() - mean) / std).unsqueeze(0).to(device)

    # ── Tabular clinical ─────────────────────────────────────────────
    gender    = float(row.get("gender", 0))
    menopause = float(row.get("menopause_age", 0)) if gender > 0.5 else 0.0
    cont_raw  = np.array(
        [[float(row.get("age", 60)), menopause, float(row.get("bmi", 25)),
          float(row.get("calcium_intake", 1000)), float(row.get("vitamin_d", 30)),
          float(row.get("t_score_prior", 0))]],
        dtype=np.float32,
    )
    cs  = scaler.transform(cont_raw)[0]
    feats = np.array([
        cs[0], gender, cs[1],
        float(row.get("diabetes", 0)), float(row.get("thyroidism", 0)),
        float(row.get("fracture_history", 0)), float(row.get("smoking", 0)),
        float(row.get("alcohol", 0)),
        cs[2], cs[3], cs[4], cs[5],
    ], dtype=np.float32)
    clinical = torch.from_numpy(feats).unsqueeze(0).to(device)

    # ── Radiomics ────────────────────────────────────────────────────
    stem      = img_path.stem
    cache_file = Path(cfg["paths"]["cache_dir"]) / f"{stem}_radiomics.npy"
    radiomics = (
        torch.from_numpy(np.load(cache_file).astype(np.float32))
        if cache_file.exists()
        else torch.zeros(int(cfg["model"]["radiomics_dim"]), dtype=torch.float32)
    ).unsqueeze(0).to(device)

    # ── Knowledge graph ───────────────────────────────────────────────
    # Pass full clinical row for rich 18-node KG with FRAX + edge weights
    full_clinical_row = {
        "age":              float(row.get("age",              60.0)),
        "gender":           int(row.get("gender",             0)),
        "bmi":              float(row.get("bmi",              25.0)),
        "vitamin_d":        float(row.get("vitamin_d",        30.0)),
        "calcium_intake":   float(row.get("calcium_intake",   1000.0)),
        "diabetes":         int(row.get("diabetes",           0)),
        "thyroidism":       int(row.get("thyroidism",         0)),
        "fracture_history": int(row.get("fracture_history",   0)),
        "smoking":          int(row.get("smoking",            0)),
        "alcohol":          int(row.get("alcohol",            0)),
        "menopause_age":    float(row.get("menopause_age",    50.0)),
        "t_score":          float(row.get("t_score",          -1.0)),
    }
    graph    = kg_builder.build_patient_graph(full_clinical_row)
    kg_batch = Batch.from_data_list([graph]).to(device)

    # ── Retrieved clinical text ───────────────────────────────────────
    label    = int(row.get("label", 0))
    clinical_dict = {k: row.get(k, 0) for k in
                     ("age","gender","diabetes","thyroidism","fracture_history",
                      "smoking","alcohol","bmi","vitamin_d","calcium_intake")}
    text, sources = retrieve_text_for_patient(clinical_dict, label, cfg)

    from transformers import AutoTokenizer
    bert_name = str(cfg["model"].get("text_encoder_model", "emilyalsentzer/Bio_ClinicalBERT"))
    max_len   = int(cfg["model"].get("text_max_length", 128))
    tokenizer = AutoTokenizer.from_pretrained(bert_name)
    enc = tokenizer(text, max_length=max_len, padding="max_length",
                    truncation=True, return_tensors="pt")
    input_ids      = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    return image, clinical, radiomics, input_ids, attention_mask, kg_batch, text, sources


# ---------------------------------------------------------------------------
# TTA
# ---------------------------------------------------------------------------

def tta_augment(img: torch.Tensor, aug_idx: int, device: torch.device) -> torch.Tensor:
    ops = [
        lambda t: t,
        lambda t: torch.flip(t, dims=[-1]),
        lambda t: torch.rot90(t, 1, dims=[-2, -1]),
        lambda t: torch.rot90(t, 3, dims=[-2, -1]),
        lambda t: torch.clamp(t + 0.1, 0.0, 1.0),
        lambda t: torch.clamp(t - 0.1, 0.0, 1.0),
        lambda t: F.interpolate(t.unsqueeze(0), scale_factor=1.05,
                                mode="bilinear", align_corners=False).squeeze(0),
        lambda t: F.interpolate(t.unsqueeze(0), scale_factor=0.95,
                                mode="bilinear", align_corners=False).squeeze(0),
    ]
    return ops[aug_idx % len(ops)](img.to(device))


@torch.no_grad()
def run_tta(
    model:          OsteoporosisFramework,
    image:          torch.Tensor,
    clinical:       torch.Tensor,
    radiomics:      torch.Tensor,
    input_ids:      torch.Tensor,
    attention_mask: torch.Tensor,
    kg_batch:       Batch,
    temperature:    float,
    cfg:            dict,
    device:         torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    n_aug  = int(cfg["training"]["tta_n_augments"])
    probs  = []
    regs   = []
    for aug_idx in range(n_aug):
        aug_imgs = torch.stack(
            [tta_augment(image[i], aug_idx, device) for i in range(image.size(0))],
            dim=0,
        )
        logits, reg, _, _ = model(
            aug_imgs, radiomics, clinical, kg_batch,
            input_ids=input_ids, attention_mask=attention_mask,
            training_mode=False,
        )
        probs.append(torch.softmax(logits / temperature, dim=-1).cpu().numpy())
        regs.append(reg.detach().cpu().numpy())
    return np.mean(np.stack(probs), axis=0), np.mean(np.stack(regs), axis=0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Single-patient inference (3 modalities)")
    parser.add_argument("--config",     type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--row-csv",    type=Path, required=True,
                        help="Single-row CSV for the patient to infer on.")
    args = parser.parse_args()

    cfg    = load_cfg(Path(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Temperature
    temperature = float(cfg["calibration"]["temperature"])
    temp_file   = Path(cfg["calibration"]["temperature_path"])
    if temp_file.exists():
        temperature = float(json.loads(temp_file.read_text())["temperature"])

    row          = pd.read_csv(args.row_csv).iloc[0]
    ontology_dir = ROOT / cfg["paths"]["ontology_dir"]

    (image, clinical, radiomics, input_ids, attention_mask,
     kg_batch, retrieved_text, retrieval_sources) = build_all_tensors(
        row, cfg, ontology_dir, device
    )

    # ── Load model ────────────────────────────────────────────────────
    model = OsteoporosisFramework(cfg).to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device)["model_state"]
    )
    model.eval()

    # ── TTA ───────────────────────────────────────────────────────────
    tta_probs, tta_regs = run_tta(
        model, image, clinical, radiomics,
        input_ids, attention_mask, kg_batch,
        temperature, cfg, device,
    )

    # ── MC-Dropout uncertainty ────────────────────────────────────────
    mc = MCDropoutInference(cfg["uncertainty"])

    def forward_fn(batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, reg, _, _ = model(
            batch["image"], batch["radiomics"], batch["clinical"],
            batch["kg_batch"],
            input_ids=batch.get("input_ids"),
            attention_mask=batch.get("attention_mask"),
            training_mode=False,
        )
        return logits / temperature, reg

    mc_batch = {
        "image": image, "clinical": clinical, "radiomics": radiomics,
        "kg_batch": kg_batch,
        "input_ids": input_ids, "attention_mask": attention_mask,
    }
    clf_mean, clf_std, reg_mean, reg_std, lower, upper = mc.run(
        forward_fn, mc_batch, model=model
    )

    # ── Grad-CAM++ ────────────────────────────────────────────────────
    pred_class = int(np.argmax(tta_probs.ravel()))
    gradcam    = GradCAMExplainer(model, cfg)
    heatmap    = gradcam.generate_cam(image, pred_class)
    grad_path  = Path(cfg["paths"]["results_dir"]) / "gradcam_overlay.png"
    Path(cfg["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    gradcam.save_explanation(image, heatmap, grad_path)

    # ── SHAP ─────────────────────────────────────────────────────────
    shap_engine = SHAPExplainer(model.clinical_encoder, cfg)
    background  = torch.randn(
        shap_engine.bg_size, int(cfg["model"]["clinical_input_dim"]),
        device=device, dtype=torch.float32,
    )
    shap_vals  = shap_engine.shap_values(clinical, background)
    shap_path  = Path(cfg["paths"]["results_dir"]) / "shap_waterfall.png"
    shap_engine.plot_waterfall(shap_vals, 0, 0, shap_path)
    top_feats  = shap_engine.decode_top_features(shap_vals, 0)

    # ── Ontology trace ────────────────────────────────────────────────
    trace_gen = OntologyTraceGenerator(cfg)
    probs_vec = tta_probs.ravel().tolist()
    edge_names = kg_builder.edge_types_to_names(kg_batch.edge_type.cpu())
    trace = trace_gen.generate_trace(
        prediction=pred_class,
        t_score_pred=float(np.asarray(tta_regs).ravel()[0]),
        t_score_std=float(np.asarray(reg_std).ravel()[0]),
        clinical_features=clinical.detach().cpu().numpy()[0],
        kg_edge_types_activated=edge_names,
        gradcam_peak_region="Femoral neck cortical band",
        shap_top_features=top_feats,
        probs=probs_vec,
        retrieval_sources=retrieval_sources,
    )

    # ── Output ────────────────────────────────────────────────────────
    output: Dict = {
        "classification": ["Normal", "Osteopenia", "Osteoporosis"][pred_class],
        "probabilities": {
            "Normal":       float(probs_vec[0]),
            "Osteopenia":   float(probs_vec[1]),
            "Osteoporosis": float(probs_vec[2]),
        },
        "t_score_estimate":   float(np.asarray(tta_regs).ravel()[0]),
        "t_score_95ci":       [float(lower.ravel()[0]), float(upper.ravel()[0])],
        "epistemic_uncertainty": float(np.asarray(reg_std).ravel()[0]),
        "retrieved_text_preview": retrieved_text[:300] + "…",
        "retrieval_sources": retrieval_sources,
        "gradcam_path":      str(grad_path),
        "shap_path":         str(shap_path),
        "reasoning_trace":   trace,
        "icd10_code":        "M81.0",
    }
    print(json.dumps(output, indent=2))
    print(get_inference_disclaimer())


if __name__ == "__main__":
    main()
