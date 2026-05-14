"""
Master training script for the osteoporosis multimodal framework.

Handles:
  - Dataset loading + weighted sampling for class imbalance
  - Differential learning rates (backbone, BERT, new layers)
  - Mixed precision training (AMP)
  - CosineAnnealingWarmRestarts scheduler
  - Stochastic Weight Averaging (SWA)
  - Encoder unfreezing at configured epochs
  - Early stopping + checkpointing
  - MLflow experiment tracking
  - Temperature scaling calibration on best checkpoint

Usage:
  python train.py
  python train.py --text-mode template --run-name ablation_template
  python train.py --fold 1
"""

import argparse
import json
import logging
import random
from contextlib import nullcontext
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
from torch.cuda.amp import GradScaler, autocast
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from data.augmentations import collate_fn, get_train_transforms, get_val_transforms
from data.multimodal_dataset import OsteoporosisDataset, CLINICAL_CONTINUOUS
from data.text_cache_builder import TextCacheBuilder
from losses.combined_loss import CombinedLoss
from models.framework import OsteoporosisFramework
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.disclosure import add_disclosures
from utils.metrics import compute_all_metrics
from utils.temperature_scaling import TemperatureScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  CLI                                                                         #
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the osteoporosis multimodal framework"
    )
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--text-mode", default=None,
                        choices=["ramg", "template", "random", "none"],
                        help="Override config experiment.text_mode (for ablation)")
    parser.add_argument("--run-name", default=None,
                        help="Override config experiment.run_name")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override training.epochs")
    parser.add_argument("--patience", type=int, default=None,
                        help="Override training.early_stopping_patience")
    parser.add_argument("--fold", type=int, default=None,
                        help="K-fold index (1-5). None = standard 70/15/15 split.")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
#  Reproducibility                                                             #
# --------------------------------------------------------------------------- #

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
#  Data loaders                                                                #
# --------------------------------------------------------------------------- #

def build_dataloaders(
    config: dict,
    text_cache: dict,
    fold_splits=None,
    fold: int = None,
):
    """
    Build train/val/test DataLoaders with weighted sampling.

    Returns (train_loader, val_loader, test_loader, test_df).
    """
    df = pd.read_csv(config["paths"]["combined_csv"])
    seed = config["project"]["seed"]

    # ---- Split strategy --------------------------------------------------
    if fold is not None and fold_splits is not None:
        split_data = fold_splits[fold - 1]
        train_df = df.iloc[split_data["train_idx"]].reset_index(drop=True)
        val_df   = df.iloc[split_data["val_idx"]].reset_index(drop=True)
        test_df  = df.iloc[split_data["test_idx"]].reset_index(drop=True)
        logger.info("Using k-fold split %d: train=%d, val=%d, test=%d",
                    fold, len(train_df), len(val_df), len(test_df))
    else:
        # 70 / 15 / 15 stratified split
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30,
                                     random_state=seed)
        train_idx, temp_idx = next(sss.split(df, df["label"]))
        df_temp = df.iloc[temp_idx].reset_index(drop=True)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50,
                                      random_state=seed)
        val_idx, test_idx = next(sss2.split(df_temp, df_temp["label"]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df   = df_temp.iloc[val_idx].reset_index(drop=True)
        test_df  = df_temp.iloc[test_idx].reset_index(drop=True)
        logger.info("Standard split: train=%d, val=%d, test=%d",
                    len(train_df), len(val_df), len(test_df))

    # ---- Scaler ----------------------------------------------------------
    scaler_path = Path(config["paths"]["scaler_path"])
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        logger.info("Loaded scaler from %s", scaler_path)
    else:
        scaler = RobustScaler()
        scaler.fit(train_df[CLINICAL_CONTINUOUS].fillna(0))
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, scaler_path)
        logger.info("Fitted and saved scaler to %s", scaler_path)

    # ---- Transforms + Datasets ------------------------------------------
    train_tf = get_train_transforms(config)
    val_tf   = get_val_transforms(config)

    train_ds = OsteoporosisDataset(train_df, config, "train",
                                   text_cache, train_tf, scaler)
    val_ds   = OsteoporosisDataset(val_df,   config, "val",
                                   text_cache, val_tf,   scaler)
    test_ds  = OsteoporosisDataset(test_df,  config, "test",
                                   text_cache, val_tf,   scaler)

    # ---- Weighted sampler -----------------------------------------------
    class_counts = train_df["label"].value_counts().sort_index()
    weights_map  = 1.0 / class_counts
    sample_w     = train_df["label"].map(weights_map).values
    sampler = WeightedRandomSampler(
        torch.tensor(sample_w, dtype=torch.float),
        num_samples=len(train_ds),
        replacement=True,
    )

    cfg_t    = config["training"]
    collate  = lambda b: collate_fn(b, config)
    n_w      = cfg_t["num_workers"]
    pin_mem  = cfg_t["pin_memory"]

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg_t["batch_size"],
        sampler=sampler,
        num_workers=n_w,
        pin_memory=pin_mem,
        collate_fn=collate,
        persistent_workers=(n_w > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg_t["batch_size"],
        shuffle=False,
        num_workers=n_w,
        pin_memory=pin_mem,
        collate_fn=collate,
        persistent_workers=(n_w > 0),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg_t["batch_size"],
        shuffle=False,
        num_workers=n_w,
        pin_memory=pin_mem,
        collate_fn=collate,
        persistent_workers=(n_w > 0),
    )
    return train_loader, val_loader, test_loader, test_df


# --------------------------------------------------------------------------- #
#  Optimizer                                                                   #
# --------------------------------------------------------------------------- #

def build_optimizer(model: OsteoporosisFramework, config: dict):
    """
    Build AdamW optimizer with three differential learning rate groups:
      - backbone : Swin-Tiny layers (very low LR — preserve pretrained weights)
      - bert     : DistilBERT layers (lowest LR — delicate language model)
      - new_layers: everything else (standard higher LR)
    """
    cfg_opt = config["training"]["optimizer"]

    new_layer_params = (
        list(model.vision.proj.parameters()) +
        list(model.vision.proj_no_radiomics.parameters()) +
        list(model.vision.radiomics_norm.parameters()) +
        list(model.clinical.bert_proj.parameters()) +
        list(model.clinical.tabnet.parameters()) +
        list(model.clinical.gate_bert.parameters()) +
        list(model.clinical.gate_tabnet.parameters()) +
        list(model.clinical.norm.parameters()) +
        list(model.kg.parameters()) +
        list(model.fusion.parameters()) +
        list(model.clf_head.parameters()) +
        list(model.reg_head.parameters())
    )

    param_groups = [
        {
            "params": list(model.vision.backbone.parameters()),
            "lr":     cfg_opt["backbone_lr"],
            "name":   "backbone",
        },
        {
            "params": list(model.clinical.bert.parameters()),
            "lr":     cfg_opt["bert_lr"],
            "name":   "bert",
        },
        {
            "params": new_layer_params,
            "lr":     cfg_opt["new_layers_lr"],
            "name":   "new_layers",
        },
    ]
    return torch.optim.AdamW(param_groups, weight_decay=cfg_opt["weight_decay"])


# --------------------------------------------------------------------------- #
#  Training / Validation epoch                                                 #
# --------------------------------------------------------------------------- #

def run_epoch(
    model: OsteoporosisFramework,
    loader: DataLoader,
    criterion: CombinedLoss,
    optimizer: torch.optim.Optimizer,
    scaler_amp: GradScaler,
    device: str,
    config: dict,
    training: bool = True,
) -> dict:
    """
    Run one full training or validation epoch.

    Parameters
    ----------
    model, loader, criterion, optimizer, scaler_amp, device, config.
    training : bool
        True for training, False for validation.

    Returns
    -------
    dict of averaged metrics including loss components.
    """
    model.train() if training else model.eval()

    total_loss = 0.0
    comp_sums  = {"ordinal": 0.0, "focal": 0.0,
                  "consistency": 0.0, "regression": 0.0}
    all_logits, all_preds, all_labels = [], [], []
    all_reg, all_t = [], []

    use_amp = config["training"]["mixed_precision"]
    amp_ctx = autocast() if (use_amp and device == "cuda") else nullcontext()

    with tqdm(loader, leave=False, desc="train" if training else "val") as pbar:
        for batch in pbar:
            labels   = batch["label"].to(device)
            t_scores = batch["t_score"].to(device)
            has_real = batch["has_real_clinical"].to(device)

            with amp_ctx:
                out = model.forward(batch, device)
                loss, loss_dict = criterion(
                    out["clf_logits"],
                    out["reg_pred"],
                    labels,
                    t_scores,
                    has_real,
                    soft_labels=batch.get("soft_labels"),
                    lam=batch.get("cutmix_lam"),
                )

            if training:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        config["training"]["grad_clip"],
                    )
                    scaler_amp.step(optimizer)
                    scaler_amp.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        config["training"]["grad_clip"],
                    )
                    optimizer.step()

            total_loss += loss.item()
            for k in comp_sums:
                comp_sums[k] += loss_dict.get(k, 0.0)

            with torch.no_grad():
                probs = torch.softmax(out["clf_logits"], dim=-1)
                preds = probs.argmax(dim=-1)

            all_logits.append(out["clf_logits"].detach().cpu())
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_reg.append(out["reg_pred"].detach().cpu())
            all_t.append(t_scores.cpu())

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    n = max(len(loader), 1)
    avg_loss  = total_loss / n
    avg_comps = {k: v / n for k, v in comp_sums.items()}

    all_logits = torch.cat(all_logits)
    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_reg    = torch.cat(all_reg)
    all_t      = torch.cat(all_t)

    metrics = compute_all_metrics(
        all_labels.numpy(),
        all_preds.numpy(),
        torch.softmax(all_logits, dim=-1).numpy(),
        all_reg.numpy(),
        all_t.numpy(),
    )
    metrics["loss"] = avg_loss
    for k, v in avg_comps.items():
        metrics[f"loss_{k}"] = v

    return metrics


# --------------------------------------------------------------------------- #
#  Main                                                                        #
# --------------------------------------------------------------------------- #

def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # CLI overrides
    if args.text_mode:
        config["experiment"]["text_mode"] = args.text_mode
    if args.run_name:
        config["experiment"]["run_name"]  = args.run_name
    if args.epochs:
        config["training"]["epochs"]      = args.epochs
    if args.patience:
        config["training"]["early_stopping_patience"] = args.patience

    set_all_seeds(config["project"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)
    if device == "cuda":
        logger.info("GPU: %s | VRAM: %.1f GB",
                    torch.cuda.get_device_name(0),
                    torch.cuda.get_device_properties(0).total_memory / 1e9)

    # Setup output directories
    for key in ["checkpoint_dir", "results_dir", "cache_dir", "mlflow_uri"]:
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)

    # Load text cache
    logger.info("Loading text cache…")
    text_builder = TextCacheBuilder(args.config)
    text_cache   = text_builder.load()
    logger.info("Text cache: %d entries", len(text_cache))

    # Load fold splits
    fold_splits = None
    if args.fold is not None:
        fp = Path(config["paths"]["fold_splits"])
        if fp.exists():
            with open(fp) as f:
                fold_splits = json.load(f)

    # Build dataloaders
    logger.info("Building dataloaders…")
    train_loader, val_loader, test_loader, test_df = build_dataloaders(
        config, text_cache, fold_splits, args.fold
    )

    # Build model, loss, optimizer, schedulers
    logger.info("Building model…")
    model     = OsteoporosisFramework(config).to(device)
    criterion = CombinedLoss(config)
    optimizer = build_optimizer(model, config)

    cfg_sched = config["training"]["scheduler"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=cfg_sched["T_0"],
        T_mult=cfg_sched["T_mult"],
        eta_min=cfg_sched["eta_min"],
    )
    scaler_amp = GradScaler(enabled=(config["training"]["mixed_precision"]
                                     and device == "cuda"))
    swa_model  = AveragedModel(model)
    swa_sched  = SWALR(optimizer, swa_lr=1e-5, anneal_epochs=10)

    # MLflow
    mlflow.set_tracking_uri(config["paths"]["mlflow_uri"])
    mlflow.set_experiment(config["project"]["name"])

    run_name = config["experiment"]["run_name"]
    if args.fold:
        run_name += f"_fold{args.fold}"

    cfg_t       = config["training"]
    n_epochs    = cfg_t["epochs"]
    patience    = cfg_t["early_stopping_patience"]
    swa_start   = cfg_t["swa_start_epoch"]
    unfreeze_ep = cfg_t.get("backbone_unfreeze_epoch",
                             config["model"].get("backbone_unfreeze_epoch", 10))

    best_val_f1     = 0.0
    patience_counter = 0
    val_metrics: dict = {}

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "backbone":       config["model"]["backbone"],
            "bert_model":     config["model"]["bert_model"],
            "batch_size":     cfg_t["batch_size"],
            "text_mode":      config["experiment"]["text_mode"],
            "kg_num_bases":   config["model"]["kg_num_bases"],
            "kg_num_nodes":   config["model"]["kg_num_nodes"],
            "fold":           args.fold,
        })

        for epoch in range(1, n_epochs + 1):
            logger.info("Epoch %d/%d", epoch, n_epochs)

            # Unfreeze encoders at configured epoch
            if epoch == unfreeze_ep:
                model.unfreeze_encoders()
                for grp in optimizer.param_groups:
                    if grp.get("name") in ["backbone", "bert"]:
                        grp["lr"] = grp["lr"] * 0.1
                logger.info("  Encoders unfrozen at epoch %d", epoch)

            # ---- Train ----
            train_metrics = run_epoch(
                model, train_loader, criterion, optimizer,
                scaler_amp, device, config, training=True,
            )

            # ---- Validate ----
            with torch.no_grad():
                val_metrics = run_epoch(
                    model, val_loader, criterion, optimizer,
                    scaler_amp, device, config, training=False,
                )

            # Scheduler step
            if epoch >= swa_start:
                swa_model.update_parameters(model)
                swa_sched.step()
            else:
                scheduler.step()

            # MLflow logging
            mlflow.log_metrics(
                {f"train_{k}": v for k, v in train_metrics.items()
                 if isinstance(v, (int, float))},
                step=epoch,
            )
            mlflow.log_metrics(
                {f"val_{k}": v for k, v in val_metrics.items()
                 if isinstance(v, (int, float))},
                step=epoch,
            )

            val_f1 = val_metrics.get("f1_macro", 0.0) or 0.0
            logger.info(
                "  Train loss=%.4f | Val loss=%.4f | Val AUC=%.4f | Val F1=%.4f",
                train_metrics.get("loss", 0),
                val_metrics.get("loss", 0),
                val_metrics.get("auc_macro", 0),
                val_f1,
            )

            # Early stopping + checkpointing
            ckpt_dir = Path(config["paths"]["checkpoint_dir"])
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                save_checkpoint(
                    model, optimizer, epoch, val_metrics,
                    ckpt_dir / f"{run_name}_best.pt",
                )
                logger.info("  ✓ New best Val F1: %.4f", best_val_f1)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info("  Early stopping at epoch %d", epoch)
                    break

            if epoch % 10 == 0:
                save_checkpoint(
                    model, optimizer, epoch, val_metrics,
                    ckpt_dir / f"{run_name}_epoch{epoch}.pt",
                )

        # SWA BN update
        if n_epochs >= swa_start:
            logger.info("Updating SWA batch normalisation statistics…")
            update_bn(train_loader, swa_model, device=device)
            save_checkpoint(
                swa_model, optimizer, n_epochs, val_metrics,
                ckpt_dir / f"{run_name}_swa.pt",
            )
            logger.info("SWA checkpoint saved")

        # Temperature scaling on best checkpoint
        logger.info("Running temperature scaling calibration…")
        best_ckpt = ckpt_dir / f"{run_name}_best.pt"
        if best_ckpt.exists():
            load_checkpoint(model, best_ckpt)
            ts = TemperatureScaler(model, device)
            ts.calibrate(val_loader)
            ts.save(ckpt_dir / f"{run_name}_temperature.pt")

        mlflow.log_metric("best_val_f1", best_val_f1)
        logger.info("Training complete. Best Val F1: %.4f", best_val_f1)


if __name__ == "__main__":
    main()
