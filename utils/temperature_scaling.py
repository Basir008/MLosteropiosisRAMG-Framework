"""
Temperature scaling for post-hoc model calibration.

Learns a single scalar temperature T that minimises NLL
on the validation set. Applied as: calibrated_logits = logits / T.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class TemperatureScaler:
    """
    Post-hoc calibration via temperature scaling.

    A single temperature T in [0.1, 5.0] is optimised to minimise
    cross-entropy on held-out validation logits.
    """

    def __init__(self, model: nn.Module, device: str) -> None:
        """
        Parameters
        ----------
        model : nn.Module
            OsteoporosisFramework (must be in eval mode).
        device : str
        """
        self.model  = model
        self.device = device
        self.temperature: float = 1.0

    def calibrate(self, val_loader: DataLoader) -> float:
        """
        Find optimal temperature on validation set.

        Parameters
        ----------
        val_loader : DataLoader

        Returns
        -------
        float — optimal temperature.
        """
        self.model.eval()
        all_logits = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                labels = batch["label"]
                logits, _ = self.model.forward_inference(batch, self.device)
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())

        logits_tensor = torch.cat(all_logits)   # (N, 3)
        labels_tensor = torch.cat(all_labels)   # (N,)

        def nll(T: float) -> float:
            """Negative log-likelihood at temperature T."""
            T = float(T)
            if T <= 0:
                return 1e9
            scaled = logits_tensor / T
            log_probs = torch.log_softmax(scaled, dim=-1)
            nll_val = -log_probs[range(len(labels_tensor)), labels_tensor.long()].mean()
            return float(nll_val)

        result = minimize_scalar(nll, bounds=(0.1, 5.0), method="bounded")
        self.temperature = float(result.x)
        logger.info("Temperature scaling: T* = %.4f", self.temperature)
        return self.temperature

    def transform(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply temperature scaling to raw logits.

        Parameters
        ----------
        logits : torch.Tensor
            (B, C) raw model logits.

        Returns
        -------
        torch.Tensor
            Temperature-scaled logits (B, C).
        """
        return logits / max(self.temperature, 1e-6)

    def save(self, path: "Path | str") -> None:
        """Save temperature to a .pt file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"temperature": self.temperature}, path)
        logger.info("Temperature saved to %s", path)

    def load(self, path: "Path | str") -> None:
        """Load temperature from a .pt file."""
        path = Path(path)
        if not path.exists():
            logger.warning("Temperature file not found: %s", path)
            return
        state = torch.load(path, map_location="cpu")
        self.temperature = float(state.get("temperature", 1.0))
        logger.info("Temperature loaded: %.4f from %s", self.temperature, path)
