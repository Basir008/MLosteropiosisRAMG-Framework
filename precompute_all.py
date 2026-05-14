"""
Master precomputation script.

Runs all data preparation steps in correct order:
  Step 1: Combine datasets → combined_dataset.csv          (~2 min)
  Step 2: Extract radiomics features for all images        (~20-40 min)
  Step 3: Build patient text cache (RAMG + template)       (~5-10 min)
  Step 4: Generate k-fold cross-validation splits          (<1 min)
  Step 5: Verify all caches and print summary

Total estimated time: ~30-55 minutes on Kaggle T4.

Usage:
  python precompute_all.py
  python precompute_all.py --skip-radiomics    # quick test
  python precompute_all.py --skip-text         # if text cache exists
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute all caches for the osteoporosis framework")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--skip-radiomics", action="store_true",
        help="Skip radiomics extraction (use existing cache)"
    )
    parser.add_argument(
        "--skip-text", action="store_true",
        help="Skip text cache rebuild (use existing cache)"
    )
    parser.add_argument(
        "--n-workers", type=int, default=4,
        help="Number of parallel workers for radiomics extraction"
    )
    return parser.parse_args()


def step_header(n: int, title: str, estimate: str) -> None:
    print(f"\n{'='*60}")
    print(f"  STEP {n}: {title}")
    print(f"  Estimated time: {estimate}")
    print(f"{'='*60}")


def main():
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)

    paths = config["paths"]
    cache_dir    = Path(paths["cache_dir"])
    combined_csv = Path(paths["combined_csv"])
    results_dir  = Path(paths.get("results_dir", "/kaggle/working/results"))

    # Create output directories
    for d in [cache_dir, combined_csv.parent, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    global_start = time.time()

    # =================================================================== #
    # STEP 1: Combine datasets                                             #
    # =================================================================== #
    step_header(1, "Combine datasets", "~2 minutes")
    t0 = time.time()

    if combined_csv.exists():
        print(f"  combined_dataset.csv already exists at {combined_csv}")
        print("  Loading existing combined dataset...")
        combined_df = pd.read_csv(combined_csv)
        print(f"  Loaded {len(combined_df)} rows.")
    else:
        from data.dataset_combiner import DatasetCombiner
        combiner = DatasetCombiner(seed=config["project"]["seed"])
        combined_df = combiner.combine_and_save(
            mendeley_dir=paths["mendeley_dir"],
            multiclass_dir=paths["multiclass_dir"],
            output_path=str(combined_csv),
        )
        print(f"  Combined dataset: {len(combined_df)} samples")

    print(f"  Step 1 completed in {time.time()-t0:.1f}s")

    # =================================================================== #
    # STEP 2: Radiomics extraction                                         #
    # =================================================================== #
    step_header(2, "Radiomics feature extraction", "~20-40 minutes (most images)")

    if args.skip_radiomics:
        print("  --skip-radiomics: skipping radiomics extraction")
        t_rad_done = 0.0
    else:
        t0 = time.time()
        from data.radiomics_extractor import RadiomicsExtractor

        extractor = RadiomicsExtractor()
        image_paths = combined_df["image_path"].dropna().unique().tolist()
        print(f"  Extracting radiomics for {len(image_paths)} images "
              f"using {args.n_workers} workers...")

        _ = extractor.batch_extract(
            image_paths=image_paths,
            cache_dir=str(cache_dir),
            n_workers=args.n_workers,
        )
        t_rad_done = time.time() - t0
        print(f"  Radiomics extraction completed in {t_rad_done:.1f}s")

        # Count cached files
        n_cached = len(list(cache_dir.glob("*_radiomics.npy")))
        print(f"  Cached radiomics files: {n_cached}/{len(image_paths)}")

    # =================================================================== #
    # STEP 3: Text cache                                                   #
    # =================================================================== #
    step_header(3, "Build patient text cache", "~5-10 minutes")

    text_cache_path = Path(paths.get("text_cache",
                                     str(cache_dir / "patient_texts.json")))

    if args.skip_text and text_cache_path.exists():
        print(f"  --skip-text: using existing text cache at {text_cache_path}")
    else:
        t0 = time.time()
        from data.text_cache_builder import TextCacheBuilder

        builder = TextCacheBuilder(args.config)
        text_cache = builder.build(combined_df, force_rebuild=not text_cache_path.exists())
        t_text_done = time.time() - t0

        ramg_count = sum(1 for v in text_cache.values() if v.get("mode") == "ramg")
        tmpl_count = sum(1 for v in text_cache.values() if v.get("mode") == "template")
        print(f"  Text cache: {len(text_cache)} patients "
              f"(RAMG={ramg_count}, Template={tmpl_count})")
        print(f"  Text cache completed in {t_text_done:.1f}s")

    # =================================================================== #
    # STEP 4: K-fold splits                                                #
    # =================================================================== #
    step_header(4, "Generate k-fold cross-validation splits", "<1 minute")

    fold_splits_path = Path(paths.get("fold_splits",
                                      str(cache_dir / "fold_splits.json")))

    if fold_splits_path.exists():
        print(f"  Fold splits already exist at {fold_splits_path}")
    else:
        t0 = time.time()
        from sklearn.model_selection import StratifiedKFold
        import numpy as np

        n_folds = config["data"]["kfold_n"]
        skf = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=config["project"]["seed"],
        )

        # Stratify by label
        labels = combined_df["label"].values
        fold_splits = []
        for fold_i, (train_idx, val_idx) in enumerate(skf.split(combined_df, labels)):
            # Use last 20% of val for test
            n_test = max(1, len(val_idx) // 5)
            test_idx = val_idx[:n_test]
            actual_val_idx = val_idx[n_test:]
            fold_splits.append({
                "fold":      fold_i + 1,
                "train_idx": train_idx.tolist(),
                "val_idx":   actual_val_idx.tolist(),
                "test_idx":  test_idx.tolist(),
            })

        with open(fold_splits_path, "w") as f:
            json.dump(fold_splits, f)

        print(f"  Generated {n_folds}-fold splits")
        for fs in fold_splits:
            print(f"    Fold {fs['fold']}: train={len(fs['train_idx'])}, "
                  f"val={len(fs['val_idx'])}, test={len(fs['test_idx'])}")
        print(f"  Saved to {fold_splits_path}")
        print(f"  Completed in {time.time()-t0:.1f}s")

    # =================================================================== #
    # STEP 5: Verification                                                 #
    # =================================================================== #
    step_header(5, "Verification", "Instant")

    checks = {
        "combined_dataset.csv": combined_csv,
        "patient_texts.json":   text_cache_path,
        "fold_splits.json":     fold_splits_path,
        "bm25_index.pkl":       cache_dir / "bm25_index.pkl",
    }

    all_ok = True
    for name, path in checks.items():
        exists = Path(path).exists()
        status = "✓" if exists else "✗ MISSING"
        print(f"  {status}  {name}: {path}")
        if not exists and name not in ["bm25_index.pkl"]:
            all_ok = False

    n_rad = len(list(cache_dir.glob("*_radiomics.npy")))
    print(f"  ✓  Radiomics cache: {n_rad} files in {cache_dir}")

    total_elapsed = time.time() - global_start
    print(f"\n{'='*60}")
    print(f"  Precomputation total time: {total_elapsed/60:.1f} minutes")
    if all_ok:
        print("  STATUS: All cache files present — ready to train.")
        print("  Next: python setup_verify.py")
        print("        python train.py --run-name main_run")
    else:
        print("  STATUS: Some files are missing — review errors above.")
    print("=" * 60)


if __name__ == "__main__":
    main()
