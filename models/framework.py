"""
OsteoporosisFramework — master model integrating all encoder sub-modules.

Orchestrates:
  VisionEncoder → ClinicalEncoder → KGEncoder → CrossModalFusion
  → ClassificationHead + RegressionHead
"""

import logging
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from models.vision_encoder   import VisionEncoder
from models.clinical_encoder import ClinicalEncoder
from models.kg_encoder       import KGEncoder
from models.fusion           import CrossModalFusion
from models.heads            import ClassificationHead, RegressionHead

logger = logging.getLogger(__name__)


class OsteoporosisFramework(nn.Module):
    """
    End-to-end multimodal osteoporosis classification and regression model.

    Inputs per batch:
      image        : (B, 3, 224, 224)
      tabular      : (B, 12)
      clinical_text: List[str] of length B
      radiomics    : (B, 107)
      kg_data      : List[torch_geometric.data.Data] of length B

    Outputs:
      clf_logits  : (B, 3)   — ordinal classification logits
      reg_pred    : (B,)     — T-score regression prediction
      fused_repr  : (B, 512) — fused multimodal embedding (for XAI)
      + auxiliary streams
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config

        self.vision   = VisionEncoder(config)
        self.clinical = ClinicalEncoder(config)
        self.kg       = KGEncoder(config)
        self.fusion   = CrossModalFusion(config)
        self.clf_head = ClassificationHead(config)
        self.reg_head = RegressionHead(config)

        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        logger.info("OsteoporosisFramework: %.1f M parameters total", n_params)

    def forward(self, batch: dict, device: str) -> Dict[str, torch.Tensor]:
        """
        Full forward pass for training and validation.

        Parameters
        ----------
        batch : dict
            Collated batch from collate_fn.
        device : str
            'cuda' or 'cpu'.

        Returns
        -------
        dict with keys:
            clf_logits, reg_pred, fused_repr,
            vision_pooled, clinical_emb, kg_emb, feat_importance.
        """
        images    = batch["image"].to(device)
        tabular   = batch["tabular"].to(device)
        texts     = batch["clinical_text"]    # list of strings — stays CPU
        radiomics = batch["radiomics"].to(device)

        # Build batched KG from list of Data objects
        kg_data_list = batch["kg_data"]
        kg_batched   = Batch.from_data_list(kg_data_list).to(device)

        # ---- Vision stream ------------------------------------------------
        vision_pooled, vision_tokens = self.vision(images, radiomics)
        # vision_pooled : (B, 512), vision_tokens : (B, N, 768)

        # ---- Clinical stream ----------------------------------------------
        clinical_emb, feat_importance = self.clinical(
            tabular, texts, training=self.training
        )
        # clinical_emb : (B, 256)

        # ---- KG stream (injects fused repr into patient node) -------------
        kg_emb = self.kg(kg_batched, vision_pooled, clinical_emb)
        # kg_emb : (B, 256)

        # ---- Cross-modal fusion -------------------------------------------
        fused = self.fusion(
            vision_pooled, vision_tokens, clinical_emb, kg_emb,
            training=self.training,
        )
        # fused : (B, 512)

        # ---- Prediction heads ---------------------------------------------
        clf_logits = self.clf_head(fused)       # (B, 3)
        reg_pred   = self.reg_head(fused)       # (B,)

        return {
            "clf_logits":      clf_logits,
            "reg_pred":        reg_pred,
            "fused_repr":      fused,
            "vision_pooled":   vision_pooled,
            "clinical_emb":    clinical_emb,
            "kg_emb":          kg_emb,
            "feat_importance": feat_importance,
        }

    def forward_inference(
        self, batch: dict, device: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Lightweight inference pass returning logits and regression output only.

        Used by MCDropoutInference and evaluate.py.

        Parameters
        ----------
        batch : dict
        device : str

        Returns
        -------
        Tuple[clf_logits, reg_pred]
            clf_logits : (B, 3)
            reg_pred   : (B,)
        """
        out = self.forward(batch, device)
        return out["clf_logits"], out["reg_pred"]

    def unfreeze_encoders(self) -> None:
        """
        Unfreeze vision backbone and last N BERT layers.

        Called by train.py at backbone_unfreeze_epoch.
        """
        self.vision.unfreeze_all()
        self.clinical.unfreeze_bert(
            self.config["model"]["bert_unfreeze_layers"]
        )
        logger.info("OsteoporosisFramework: encoders unfrozen")
