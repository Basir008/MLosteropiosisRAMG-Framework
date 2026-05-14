"""
Model checkpoint save and load utilities.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    path: "Path | str",
) -> None:
    """
    Save model checkpoint to disk.

    Parameters
    ----------
    model : nn.Module
    optimizer : torch.optim.Optimizer
    epoch : int
        Current epoch (1-indexed).
    metrics : dict
        Validation metrics to store alongside checkpoint.
    path : Path | str
        Destination file path (.pt).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "metrics":     metrics,
    }
    torch.save(state, path)
    logger.info("Checkpoint saved → %s  (epoch %d)", path, epoch)


def load_checkpoint(
    model: nn.Module,
    path: "Path | str",
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[int, Dict[str, float]]:
    """
    Load model (and optionally optimizer) state from checkpoint.

    Parameters
    ----------
    model : nn.Module
    path : Path | str
    optimizer : optional
        If provided, also loads optimizer state.

    Returns
    -------
    Tuple[epoch, metrics]
        epoch   : int — epoch stored in checkpoint.
        metrics : dict — validation metrics stored in checkpoint.

    Raises
    ------
    FileNotFoundError if checkpoint file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model_state"])
    logger.info("Model loaded from %s (epoch %d)", path, state.get("epoch", -1))

    if optimizer is not None and "optim_state" in state:
        try:
            optimizer.load_state_dict(state["optim_state"])
        except Exception as exc:
            logger.warning("Could not load optimizer state: %s", exc)

    return state.get("epoch", 0), state.get("metrics", {})
