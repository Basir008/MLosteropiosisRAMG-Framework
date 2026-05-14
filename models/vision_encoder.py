"""
Vision encoder using Swin-Tiny backbone with radiomics fusion.

Projects vision features (768-d) optionally concatenated with
radiomics features (107-d) to a shared embedding space (512-d).
Gradient checkpointing and stage-wise freezing are supported.
"""

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import timm

logger = logging.getLogger(__name__)


class VisionEncoder(nn.Module):
    """
    Swin-Tiny vision encoder with optional radiomics integration.

    Architecture:
      Swin-Tiny backbone → global average pool → 768-d pooled
      If radiomics available:
        LayerNorm(radiomics) → cat(pooled, radiomics) → proj → 512-d
      Else:
        pooled → proj_no_radiomics → 512-d
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        c = config["model"]

        self.backbone = timm.create_model(
            c["backbone"],
            pretrained=c["backbone_pretrained"],
            num_classes=0,
            features_only=False,
        )

        if config["training"]["gradient_checkpointing"]:
            self.backbone.set_grad_checkpointing(True)
            logger.info("Gradient checkpointing enabled for Swin-Tiny")

        self._freeze_stages(c["backbone_freeze_stages"])

        vision_dim    = c["vision_embed_dim"]   # 768
        radiomics_dim = c["radiomics_dim"]       # 107
        proj_dim      = c["vision_proj_dim"]     # 512

        self.radiomics_norm = nn.LayerNorm(radiomics_dim)

        # Full projection: vision + radiomics → 512
        self.proj = nn.Sequential(
            nn.Linear(vision_dim + radiomics_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # Fallback projection: vision only → 512
        self.proj_no_radiomics = nn.Linear(vision_dim, proj_dim)

        logger.info(
            "VisionEncoder: backbone=%s, proj_dim=%d", c["backbone"], proj_dim
        )

    # ------------------------------------------------------------------
    # Stage freezing / unfreezing
    # ------------------------------------------------------------------

    def _freeze_stages(self, stages: List[int]) -> None:
        """Freeze parameters in specified Swin stages (0-indexed)."""
        if not stages:
            return
        try:
            for stage_idx in stages:
                for param in self.backbone.layers[stage_idx].parameters():
                    param.requires_grad = False
            logger.info("Frozen Swin stages: %s", stages)
        except (AttributeError, IndexError) as exc:
            logger.warning("Could not freeze stages %s: %s", stages, exc)

    def unfreeze_all(self) -> None:
        """Unfreeze all backbone parameters (called at backbone_unfreeze_epoch)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("All VisionEncoder backbone parameters unfrozen")

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def forward_features(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the Swin backbone and return pooled + patch token features.

        Parameters
        ----------
        x : torch.Tensor
            Shape (B, 3, H, W).

        Returns
        -------
        Tuple[pooled, tokens]
            pooled : (B, 768)  — global average pooled embedding
            tokens : (B, N, 768) — spatial patch tokens for cross-attention
        """
        feats = self.backbone.forward_features(x)

        if feats.dim() == 4:
            # (B, H, W, C) from Swin
            B, H, W, C = feats.shape
            tokens  = feats.reshape(B, H * W, C)
            pooled  = tokens.mean(dim=1)
        elif feats.dim() == 3:
            # (B, N, C)
            tokens = feats
            pooled = tokens.mean(dim=1)
        else:
            # (B, C) — already pooled (e.g., with head=None)
            pooled = feats
            tokens = feats.unsqueeze(1)   # minimal (B, 1, C)

        return pooled, tokens

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        radiomics: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode an image batch (with optional radiomics).

        Parameters
        ----------
        x : torch.Tensor
            (B, 3, 224, 224)
        radiomics : Optional[torch.Tensor]
            (B, 107) or None

        Returns
        -------
        Tuple[projected, tokens]
            projected : (B, 512) fused visual embedding
            tokens    : (B, N, 768) spatial tokens for cross-attention
        """
        pooled, tokens = self.forward_features(x)

        if radiomics is not None and not torch.all(radiomics == 0):
            rad_norm = self.radiomics_norm(radiomics)
            combined = torch.cat([pooled, rad_norm], dim=-1)   # (B, 875)
            projected = self.proj(combined)
        else:
            projected = self.proj_no_radiomics(pooled)

        return projected, tokens   # (B,512), (B,N,768)
