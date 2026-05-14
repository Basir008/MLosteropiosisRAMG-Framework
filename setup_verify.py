"""
Smoke test script — run this FIRST on Kaggle before any training.

Tests every major component and prints PASS/FAIL for each check.
Exits with code 1 if any test fails so Kaggle notebooks catch errors early.
"""

import sys
import traceback
import time
from pathlib import Path

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"

failures: list = []


def check(name: str, fn):
    """Run a single test and print result."""
    try:
        fn()
        print(f"{PASS} {name}")
        return True
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"{FAIL} {name}")
        print(f"       Error: {exc}")
        print(f"       {tb[:500]}")
        failures.append((name, str(exc)))
        return False


# --------------------------------------------------------------------------- #
#  Test 1: Imports                                                             #
# --------------------------------------------------------------------------- #

def test_imports():
    import torch
    import torchvision
    import timm
    import transformers
    import torch_geometric
    from torch_geometric.nn import FastRGCNConv
    import SimpleITK
    import radiomics
    import rdflib
    import rank_bm25
    import sklearn
    import scipy
    import pandas
    import numpy
    import PIL
    import cv2
    import shap
    import mlflow
    import yaml
    import skimage


# --------------------------------------------------------------------------- #
#  Test 2: Config loading                                                      #
# --------------------------------------------------------------------------- #

def test_config():
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    required_keys = ["project", "model", "training", "data",
                     "paths", "experiment", "disclosure"]
    for k in required_keys:
        assert k in cfg, f"Missing config key: {k}"
    assert cfg["model"]["kg_num_nodes"] == 18
    assert cfg["model"]["kg_num_bases"] == 6
    assert cfg["training"]["batch_size"] == 12
    assert "distilbert" in cfg["model"]["bert_model"].lower()


# --------------------------------------------------------------------------- #
#  Test 3: Kaggle input paths                                                  #
# --------------------------------------------------------------------------- #

def test_input_paths():
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    mendeley = Path(cfg["paths"]["mendeley_dir"])
    multi    = Path(cfg["paths"]["multiclass_dir"])
    mt_csv   = Path(cfg["paths"]["mtsamples_csv"])
    paths_found = []
    paths_missing = []
    for p in [mendeley, multi, mt_csv]:
        if p.exists():
            paths_found.append(str(p))
        else:
            paths_missing.append(str(p))
    if paths_missing:
        print(f"       Missing (OK if local test): {paths_missing}")


# --------------------------------------------------------------------------- #
#  Test 4: Model instantiation                                                 #
# --------------------------------------------------------------------------- #

def test_model_instantiation():
    import yaml, torch
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["model"]["backbone_pretrained"] = False  # faster for smoke test
    from models.framework import OsteoporosisFramework
    model = OsteoporosisFramework(cfg)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"       Model params: {n_params:.1f}M")
    assert n_params > 50, "Model seems too small"


# --------------------------------------------------------------------------- #
#  Test 5: Dummy forward pass                                                  #
# --------------------------------------------------------------------------- #

def test_forward_pass():
    import yaml, torch
    from torch_geometric.data import Data, Batch
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["model"]["backbone_pretrained"] = False

    from models.framework import OsteoporosisFramework
    from data.kg_builder import build_patient_graph, N_NODES

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = OsteoporosisFramework(cfg).to(device)
    model.eval()

    B = 2
    dummy_row = {
        "age": 65.0, "bmi": 24.0, "t_score": -2.2,
        "vitamin_d": 18.0, "calcium_intake": 900.0,
        "gender": 1.0, "diabetes": 0.0, "thyroidism": 0.0,
        "fracture_history": 1.0, "smoking": 0.0, "alcohol": 0.0,
        "menopause_age": 48.0,
    }
    kg_data = build_patient_graph(dummy_row)
    kg_batch = [kg_data] * B

    batch = {
        "image":             torch.zeros(B, 3, 224, 224, device=device),
        "tabular":           torch.zeros(B, 12, device=device),
        "radiomics":         torch.zeros(B, 107, device=device),
        "clinical_text":     ["dummy clinical note"] * B,
        "kg_data":           kg_batch,
        "label":             torch.zeros(B, dtype=torch.long, device=device),
        "t_score":           torch.zeros(B, device=device),
        "has_real_clinical": torch.ones(B, dtype=torch.bool, device=device),
    }

    with torch.no_grad():
        out = model.forward(batch, device)

    assert out["clf_logits"].shape == (B, 3), \
        f"clf_logits shape mismatch: {out['clf_logits'].shape}"
    assert out["reg_pred"].shape == (B,), \
        f"reg_pred shape mismatch: {out['reg_pred'].shape}"
    print(f"       Output shapes: clf={out['clf_logits'].shape}, reg={out['reg_pred'].shape}")


# --------------------------------------------------------------------------- #
#  Test 6: Combined dataset CSV                                                #
# --------------------------------------------------------------------------- #

def test_combined_csv():
    import yaml, pandas as pd
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    csv_path = Path(cfg["paths"]["combined_csv"])
    if not csv_path.exists():
        print(f"       NOT FOUND (run precompute_all.py first): {csv_path}")
        return
    df = pd.read_csv(csv_path)
    print(f"       Dataset: {len(df)} rows, labels={df['label'].value_counts().to_dict()}")
    assert "label" in df.columns
    assert "image_path" in df.columns


# --------------------------------------------------------------------------- #
#  Test 7: Cache files                                                         #
# --------------------------------------------------------------------------- #

def test_cache_files():
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    text_cache = cache_dir / "patient_texts.json"
    scaler_pkl = Path(cfg["paths"]["scaler_path"])
    for p, name in [(text_cache, "patient_texts.json"), (scaler_pkl, "scaler.pkl")]:
        status = "found" if p.exists() else "NOT FOUND (run precompute_all.py)"
        print(f"       {name}: {status}")


# --------------------------------------------------------------------------- #
#  Test 8: VRAM check                                                          #
# --------------------------------------------------------------------------- #

def test_vram():
    import torch
    if not torch.cuda.is_available():
        print("       CUDA not available — skipping VRAM check")
        return
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    name = torch.cuda.get_device_name(0)
    print(f"       GPU: {name} | VRAM: {vram_gb:.1f} GB")
    assert vram_gb >= 8, f"VRAM too low: {vram_gb:.1f} GB (need ≥8 GB)"
    print(f"       VRAM adequate for batch_size=12")


# --------------------------------------------------------------------------- #
#  Test 9: FastRGCNConv compatibility                                          #
# --------------------------------------------------------------------------- #

def test_fast_rgcn():
    import torch
    from torch_geometric.nn import FastRGCNConv

    device = "cuda" if torch.cuda.is_available() else "cpu"
    conv = FastRGCNConv(
        in_channels=64, out_channels=256,
        num_relations=12, num_bases=6
    ).to(device)

    x          = torch.randn(36, 64).to(device)   # 2 graphs x 18 nodes
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long).to(device)
    edge_type  = torch.tensor([0, 1, 2], dtype=torch.long).to(device)

    out = conv(x, edge_index, edge_type)
    assert out.shape == (36, 256), f"FastRGCNConv output shape: {out.shape}"
    print(f"       FastRGCNConv output: {out.shape} ✓")


# --------------------------------------------------------------------------- #
#  Main runner                                                                 #
# --------------------------------------------------------------------------- #

def main():
    print("\n" + "=" * 60)
    print("  OSTEOPOROSIS FRAMEWORK — SMOKE TEST")
    print("=" * 60 + "\n")

    t0 = time.time()

    check("1. Import all modules",           test_imports)
    check("2. Load config.yaml",             test_config)
    check("3. Kaggle input paths",           test_input_paths)
    check("4. Model instantiation",          test_model_instantiation)
    check("5. Dummy forward pass (B=2)",     test_forward_pass)
    check("6. Combined dataset CSV",         test_combined_csv)
    check("7. Cache files",                  test_cache_files)
    check("8. VRAM check",                   test_vram)
    check("9. FastRGCNConv compatibility",   test_fast_rgcn)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Tests completed in {elapsed:.1f}s")
    if failures:
        print(f"\n\033[91m{len(failures)} test(s) FAILED:\033[0m")
        for name, err in failures:
            print(f"  ✗ {name}: {err}")
        print("\nFix above errors before training.")
        sys.exit(1)
    else:
        print("\n\033[92mAll checks passed. Ready to train.\033[0m")


if __name__ == "__main__":
    main()
