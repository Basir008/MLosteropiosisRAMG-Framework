"""
Image augmentation pipeline for the osteoporosis multimodal framework.
Implements CLAHE preprocessing, training/validation transforms,
CutMix/MixUp augmentations, and a custom DataLoader collate function.
"""

import random
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from skimage.exposure import equalize_adapthist
from torch_geometric.data import Batch


# --------------------------------------------------------------------------- #
#  CLAHE helper                                                                #
# --------------------------------------------------------------------------- #

def apply_clahe(img_array: np.ndarray, clip_limit: float = 0.03) -> np.ndarray:
    """
    Apply CLAHE (Contrast-Limited Adaptive Histogram Equalization).

    Parameters
    ----------
    img_array : np.ndarray
        Grayscale (H, W) or RGB (H, W, 3) uint8 or float32 array.
    clip_limit : float
        Clip limit for equalize_adapthist (0–1 scale).

    Returns
    -------
    np.ndarray
        Same shape float32 array with values in [0, 1].
    """
    if img_array.dtype != np.float32:
        img_array = img_array.astype(np.float32)

    # Normalise to [0, 1] if needed
    if img_array.max() > 1.0:
        img_array = img_array / 255.0

    if img_array.ndim == 2:
        # Grayscale
        clahe_out = equalize_adapthist(img_array, clip_limit=clip_limit)
    else:
        # RGB — process each channel independently
        channels = []
        for c in range(img_array.shape[2]):
            channels.append(equalize_adapthist(img_array[:, :, c], clip_limit=clip_limit))
        clahe_out = np.stack(channels, axis=2)

    return clahe_out.astype(np.float32)


# --------------------------------------------------------------------------- #
#  CLAHE PIL wrapper                                                           #
# --------------------------------------------------------------------------- #

class _CLAHETransform:
    """PIL Image → CLAHE applied → PIL Image (grayscale converted to RGB)."""

    def __init__(self, clip_limit: float = 0.03) -> None:
        self.clip_limit = clip_limit

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("L"), dtype=np.float32) / 255.0
        clahe_arr = apply_clahe(arr, self.clip_limit)
        # Scale back to uint8
        out8 = (clahe_arr * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(out8, mode="L").convert("RGB")


# --------------------------------------------------------------------------- #
#  GaussianBlur wrapper (probability-gated)                                   #
# --------------------------------------------------------------------------- #

class _RandomGaussianBlur:
    def __init__(self, kernel_size: int = 3, p: float = 0.15) -> None:
        self.blur = T.GaussianBlur(kernel_size=kernel_size, sigma=(0.1, 2.0))
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            return self.blur(img)
        return img


# --------------------------------------------------------------------------- #
#  Public transform factories                                                  #
# --------------------------------------------------------------------------- #

def get_train_transforms(config: dict) -> Callable:
    """
    Build training transform pipeline.

    Parameters
    ----------
    config : dict
        Full config dict loaded from config.yaml.

    Returns
    -------
    Callable
        PIL Image → torch.Tensor (3, 224, 224).
    """
    aug = config["training"]["augmentation"]
    data = config["data"]

    clip_limit = data.get("clahe_clip_limit", 0.03)
    img_size = data.get("image_size", 224)
    mean = data["imagenet_mean"]
    std  = data["imagenet_std"]

    return T.Compose([
        _CLAHETransform(clip_limit=clip_limit),
        T.RandomHorizontalFlip(p=aug["flip_prob"]),
        T.RandomRotation(degrees=aug["rotate_degrees"]),
        T.RandomResizedCrop(
            size=img_size,
            scale=(aug["zoom_min"], aug["zoom_max"]),
            ratio=(0.9, 1.1),
        ),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        _RandomGaussianBlur(kernel_size=3, p=aug["smooth_prob"]),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def get_val_transforms(config: dict) -> Callable:
    """
    Build validation/test transform pipeline (no random augmentation).

    Parameters
    ----------
    config : dict
        Full config dict loaded from config.yaml.

    Returns
    -------
    Callable
        PIL Image → torch.Tensor (3, 224, 224).
    """
    data = config["data"]
    clip_limit = data.get("clahe_clip_limit", 0.03)
    img_size = data.get("image_size", 224)
    mean = data["imagenet_mean"]
    std  = data["imagenet_std"]

    return T.Compose([
        _CLAHETransform(clip_limit=clip_limit),
        T.Resize(int(img_size * 1.14)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


# --------------------------------------------------------------------------- #
#  CutMix and MixUp                                                            #
# --------------------------------------------------------------------------- #

def cutmix_batch(batch: dict, alpha: float = 1.0) -> dict:
    """
    Apply CutMix augmentation to a batch.

    Parameters
    ----------
    batch : dict
        Batch dict containing 'image', 'label', 't_score', etc.
    alpha : float
        Beta distribution parameter.

    Returns
    -------
    dict
        Modified batch with 'soft_labels' and 'cutmix_lam' keys added.
    """
    lam = float(np.random.beta(alpha, alpha))
    B = batch["image"].size(0)
    idx = torch.randperm(B)

    images = batch["image"]
    _, _, H, W = images.shape

    # Random box
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, W)
    y2 = min(cy + cut_h // 2, H)

    images = images.clone()
    images[:, :, y1:y2, x1:x2] = images[idx, :, y1:y2, x1:x2]
    lam = 1.0 - (x2 - x1) * (y2 - y1) / (W * H)

    batch = dict(batch)
    batch["image"] = images
    labels = batch["label"]
    soft = F.one_hot(labels, num_classes=3).float()
    soft_shuffled = F.one_hot(labels[idx], num_classes=3).float()
    batch["soft_labels"] = lam * soft + (1 - lam) * soft_shuffled
    batch["cutmix_lam"] = lam

    # Mix t_score proportionally
    if "t_score" in batch:
        t = batch["t_score"].clone().float()
        batch["t_score"] = lam * t + (1 - lam) * t[idx]

    return batch


def mixup_batch(batch: dict, alpha: float = 0.4) -> dict:
    """
    Apply MixUp augmentation to a batch.

    Parameters
    ----------
    batch : dict
        Batch dict.
    alpha : float
        Beta distribution parameter.

    Returns
    -------
    dict
        Modified batch with 'soft_labels' and 'cutmix_lam' keys added.
    """
    lam = float(np.random.beta(alpha, alpha))
    B = batch["image"].size(0)
    idx = torch.randperm(B)

    batch = dict(batch)
    batch["image"] = lam * batch["image"] + (1 - lam) * batch["image"][idx]

    labels = batch["label"]
    soft = F.one_hot(labels, num_classes=3).float()
    soft_shuffled = F.one_hot(labels[idx], num_classes=3).float()
    batch["soft_labels"] = lam * soft + (1 - lam) * soft_shuffled
    batch["cutmix_lam"] = lam

    if "t_score" in batch:
        t = batch["t_score"].clone().float()
        batch["t_score"] = lam * t + (1 - lam) * t[idx]

    return batch


# --------------------------------------------------------------------------- #
#  Custom collate function                                                     #
# --------------------------------------------------------------------------- #

def _to_long(v) -> torch.Tensor:
    """Convert scalar or tensor label to long tensor."""
    if isinstance(v, torch.Tensor):
        return v.long()
    return torch.tensor(int(v), dtype=torch.long)


def collate_fn(batch_list: List[dict], config: dict) -> dict:
    """
    Custom DataLoader collate function for multimodal batches.

    Handles:
    - Stacking image/tabular/radiomics tensors
    - Collecting clinical_text as list of strings
    - Batching PyG graphs via Batch.from_data_list
    - Applying CutMix/MixUp with configured probabilities

    Parameters
    ----------
    batch_list : List[dict]
        List of sample dicts from OsteoporosisDataset.__getitem__.
    config : dict
        Full config dict.

    Returns
    -------
    dict
        Collated batch ready for model.forward.
    """
    aug = config["training"]["augmentation"]

    images   = torch.stack([s["image"]    for s in batch_list])
    tabular  = torch.stack([s["tabular"]  for s in batch_list])
    radiomics = torch.stack([s["radiomics"] for s in batch_list])
    labels   = torch.stack([_to_long(s["label"]) for s in batch_list])
    t_scores = torch.stack([torch.tensor(float(s["t_score"]), dtype=torch.float32) for s in batch_list])
    has_real = torch.stack([torch.tensor(bool(s["has_real_clinical"]), dtype=torch.bool) for s in batch_list])

    clinical_texts = [s["clinical_text"] for s in batch_list]
    patient_ids    = [s["patient_id"]    for s in batch_list]
    kg_data_list   = [s["kg_data"]       for s in batch_list]
    kg_batch       = Batch.from_data_list(kg_data_list)

    batch = {
        "image":             images,
        "tabular":           tabular,
        "radiomics":         radiomics,
        "label":             labels,
        "t_score":           t_scores,
        "has_real_clinical": has_real,
        "clinical_text":     clinical_texts,
        "patient_id":        patient_ids,
        "kg_data":           kg_data_list,   # keep list for framework
        "kg_batch":          kg_batch,       # pre-batched version
        "soft_labels":       None,
        "cutmix_lam":        None,
    }

    # Apply CutMix or MixUp (mutually exclusive, CutMix has priority)
    r = random.random()
    if r < aug.get("cutmix_prob", 0.3):
        batch = cutmix_batch(batch, alpha=aug.get("cutmix_alpha", 1.0))
    elif r < aug.get("cutmix_prob", 0.3) + aug.get("mixup_prob", 0.3):
        batch = mixup_batch(batch, alpha=aug.get("mixup_alpha", 0.4))

    return batch
