"""
Prediction heads and Monte Carlo Dropout inference helper.

ClassificationHead  : fused_repr → 3-class logits
RegressionHead      : fused_repr → T-score scalar
MCDropoutInference  : helper (not nn.Module) for epistemic uncertainty
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class ClassificationHead(nn.Module):
    """3-class ordinal classification head."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        c = config["model"]
        fusion_dim  = c["fusion_dim"]    # 512
        hidden_dim  = c["head_hidden"]   # 256
        n_classes   = c["num_classes"]   # 3
        dropout_p   = c["head_dropout"]  # 0.3

        self.net = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            (B, 512) fused representation.

        Returns
        -------
        torch.Tensor
            (B, 3) classification logits.
        """
        return self.net(x)


class RegressionHead(nn.Module):
    """T-score regression head."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        c = config["model"]
        fusion_dim = c["fusion_dim"]    # 512
        hidden_dim = c["head_hidden"]   # 256
        dropout_p  = c["head_dropout"]  # 0.3

        self.net = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            (B, 512)

        Returns
        -------
        torch.Tensor
            (B,) T-score predictions.
        """
        return self.net(x).squeeze(-1)


class MCDropoutInference:
    """
    Monte Carlo Dropout inference helper for epistemic uncertainty.

    NOT an nn.Module — wraps an OsteoporosisFramework instance.
    Enables dropout layers while keeping BatchNorm in eval mode,
    then collects statistics over N forward passes.
    """

    def __init__(self, model: nn.Module, n_passes: int = 50) -> None:
        """
        Parameters
        ----------
        model : nn.Module
            OsteoporosisFramework instance.
        n_passes : int
            Number of stochastic forward passes.
        """
        self.model    = model
        self.n_passes = n_passes

    def enable_dropout(self) -> None:
        """Set model to eval except Dropout layers → stochastic inference."""
        self.model.eval()
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    def predict(self, batch: dict, device: str) -> Dict[str, torch.Tensor]:
        """
        Run MC-Dropout inference and return mean/std statistics.

        Parameters
        ----------
        batch : dict
            Collated batch dict from OsteoporosisDataset.
        device : str
            'cuda' or 'cpu'.

        Returns
        -------
        dict with keys:
            clf_mean    : (B, 3) mean class probabilities
            clf_std     : (B, 3) std of class probabilities
            reg_mean    : (B,) mean T-score prediction
            reg_std     : (B,) std of T-score prediction
            reg_ci_lower: (B,) lower 95% confidence bound
            reg_ci_upper: (B,) upper 95% confidence bound
        """
        self.enable_dropout()
        clf_preds = []
        reg_preds = []

        with torch.no_grad():
            for _ in range(self.n_passes):
                clf_logits, reg_pred = self.model.forward_inference(batch, device)
                clf_preds.append(F.softmax(clf_logits, dim=-1).cpu())
                reg_preds.append(reg_pred.cpu())

        clf_stack = torch.stack(clf_preds)  # (T, B, 3)
        reg_stack = torch.stack(reg_preds)  # (T, B)

        reg_mean = reg_stack.mean(0)
        reg_std  = reg_stack.std(0)

        return {
            "clf_mean":     clf_stack.mean(0),           # (B, 3)
            "clf_std":      clf_stack.std(0),            # (B, 3)
            "reg_mean":     reg_mean,                    # (B,)
            "reg_std":      reg_std,                     # (B,)
            "reg_ci_lower": reg_mean - 1.96 * reg_std,  # (B,)
            "reg_ci_upper": reg_mean + 1.96 * reg_std,  # (B,)
        }
