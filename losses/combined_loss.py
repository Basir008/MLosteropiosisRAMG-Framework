"""
Combined loss function for the osteoporosis multimodal framework.

Combines four loss components:
  1. OrdinalLoss       — ordinal BCE for cumulative class boundaries
  2. FocalLoss         — per-class focal classification loss
  3. ConsistencyLoss   — penalises non-monotonic cumulative probs
  4. RegressionLoss    — Huber loss on T-score, weighted by data quality

Supports soft labels from CutMix/MixUp augmentations.
"""

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Component losses                                                            #
# --------------------------------------------------------------------------- #

class OrdinalLoss(nn.Module):
    """
    Ordinal cross-entropy via cumulative binary targets.

    For C=3 classes, creates 2 binary tasks:
      k=0: label > 0  (Not Normal)
      k=1: label > 1  (Osteoporosis vs rest)
    """

    def __init__(self, class_weights: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, 3) classification logits.
        labels : (B,) integer class labels OR (B, 3) soft labels.

        Returns
        -------
        torch.Tensor — scalar loss.
        """
        if logits.shape[-1] < 2:
            return torch.tensor(0.0, device=logits.device)

        # Cumulative boundary logits (first 2 dimensions)
        cum_logits = logits[:, :2]   # (B, 2)

        if labels.dim() == 2:
            # Soft labels: convert to soft cumulative targets
            # P(label > k) = sum_{j>k} soft_label[j]
            hard = labels.argmax(dim=-1)   # use argmax for thresholds
        else:
            hard = labels.long()

        # Binary targets: target_k = 1 if label > k
        t0 = (hard > 0).float()   # (B,)
        t1 = (hard > 1).float()   # (B,)
        cum_targets = torch.stack([t0, t1], dim=1)   # (B, 2)

        loss = F.binary_cross_entropy_with_logits(
            cum_logits, cum_targets, reduction="none"
        )   # (B, 2)

        # Apply class weights if provided
        if self.class_weights is not None and labels.dim() == 1:
            w = self.class_weights[hard.clamp(0, len(self.class_weights) - 1)]
            loss = loss * w.unsqueeze(1)

        return loss.mean()


class FocalLoss(nn.Module):
    """
    Multi-class focal loss with per-class alpha weighting.

    Reduces loss contribution from easy examples,
    focusing on hard/minority class samples.
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, 3)
        labels : (B,) integer or (B, 3) soft labels.

        Returns
        -------
        torch.Tensor — scalar loss.
        """
        log_probs = F.log_softmax(logits, dim=-1)
        probs     = log_probs.exp()

        if labels.dim() == 2:
            # Soft labels (MixUp/CutMix)
            ce_loss = -(labels * log_probs).sum(dim=-1)          # (B,)
            pt = (labels * probs).sum(dim=-1).clamp(1e-6, 1.0)  # (B,)
        else:
            hard = labels.long()
            ce_loss = F.nll_loss(log_probs, hard, reduction="none")  # (B,)
            pt = probs.gather(1, hard.unsqueeze(1)).squeeze(1)

        focal_factor = (1.0 - pt) ** self.gamma

        if self.alpha is not None:
            if labels.dim() == 2:
                alpha_t = (labels * self.alpha).sum(dim=-1)
            else:
                alpha_t = self.alpha[labels.long().clamp(0, len(self.alpha) - 1)]
            focal_loss = alpha_t * focal_factor * ce_loss
        else:
            focal_loss = focal_factor * ce_loss

        return focal_loss.mean()


class ConsistencyLoss(nn.Module):
    """
    Penalises violations of monotonicity in cumulative probabilities.

    For ordinal classification, P(Y<=k) should be non-decreasing.
    """

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, 3)

        Returns
        -------
        torch.Tensor — scalar penalty.
        """
        probs     = F.softmax(logits, dim=-1)                 # (B, 3)
        cum_probs = torch.cumsum(probs, dim=-1)               # (B, 3)
        # Penalise decrease in cumulative: cum[k] > cum[k+1] → violation
        violations = F.relu(cum_probs[:, :-1] - cum_probs[:, 1:])
        return violations.mean()


# --------------------------------------------------------------------------- #
#  Combined loss                                                               #
# --------------------------------------------------------------------------- #

class CombinedLoss(nn.Module):
    """
    Weighted combination of Ordinal + Focal + Consistency + Regression losses.

    Regression loss is downweighted for patients with synthetic clinical
    features (has_real_clinical=False) to reflect reduced T-score fidelity.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        lc = config["training"]["loss"]

        self.w_ord    = lc["ordinal_weight"]
        self.w_focal  = lc["focal_weight"]
        self.w_cons   = lc["consistency_weight"]
        self.w_reg    = lc["regression_weight"]

        self.real_reg_w  = lc["real_clinical_reg_weight"]
        self.synth_reg_w = lc["synthetic_clinical_reg_weight"]

        # Class weights tensor
        cw = torch.tensor(lc["class_weights"], dtype=torch.float32)

        # Per-class focal alpha
        alpha = torch.tensor(lc["focal_alpha"], dtype=torch.float32)

        self.ordinal     = OrdinalLoss(class_weights=cw)
        self.focal       = FocalLoss(alpha=alpha, gamma=lc["focal_gamma"])
        self.consistency = ConsistencyLoss()
        self.huber_delta = lc["huber_delta"]

        logger.info(
            "CombinedLoss: w_ord=%.2f, w_focal=%.2f, w_cons=%.2f, w_reg=%.2f",
            self.w_ord, self.w_focal, self.w_cons, self.w_reg,
        )

    def forward(
        self,
        clf_logits: torch.Tensor,
        reg_pred: torch.Tensor,
        labels: torch.Tensor,
        t_scores: torch.Tensor,
        has_real_clinical: torch.Tensor,
        soft_labels: Optional[torch.Tensor] = None,
        lam: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.

        Parameters
        ----------
        clf_logits : (B, 3)
        reg_pred : (B,)
        labels : (B,) long
        t_scores : (B,) float
        has_real_clinical : (B,) bool
        soft_labels : (B, 3) float, optional — from CutMix/MixUp
        lam : float, optional — mixing coefficient

        Returns
        -------
        Tuple[total_loss, loss_dict]
        """
        # --- Classification losses -----------------------------------------
        if soft_labels is not None and lam is not None:
            L_ord   = (lam * self.ordinal(clf_logits, labels)
                       + (1 - lam) * self.ordinal(clf_logits, soft_labels))
            L_focal = (lam * self.focal(clf_logits, labels)
                       + (1 - lam) * self.focal(clf_logits, soft_labels))
        else:
            L_ord   = self.ordinal(clf_logits, labels)
            L_focal = self.focal(clf_logits, labels)

        L_cons = self.consistency(clf_logits)

        # --- Regression loss -----------------------------------------------
        L_reg_per_sample = F.huber_loss(
            reg_pred, t_scores,
            delta=self.huber_delta, reduction="none",
        )

        real_weight = torch.where(
            has_real_clinical,
            torch.full_like(reg_pred, self.real_reg_w),
            torch.full_like(reg_pred, self.synth_reg_w),
        )
        L_reg = (L_reg_per_sample * real_weight).mean()

        # --- Total -----------------------------------------------------------
        total = (
            self.w_ord   * L_ord   +
            self.w_focal * L_focal +
            self.w_cons  * L_cons  +
            self.w_reg   * L_reg
        )

        loss_dict = {
            "total":       total.item(),
            "ordinal":     L_ord.item(),
            "focal":       L_focal.item(),
            "consistency": L_cons.item(),
            "regression":  L_reg.item(),
        }
        return total, loss_dict
