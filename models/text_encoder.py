"""
text_encoder.py

ClinicalBERT-based encoder for BM25-retrieved clinical text.

Architecture
------------
  Pre-trained model : emilyalsentzer/Bio_ClinicalBERT (BERT-base, 768-D)
  Output            : [CLS] token  →  LayerNorm  →  GELU  →  Dropout
                      →  Linear(768, text_proj_dim)
  Default proj dim  : 256   (matches clinical_out_dim for symmetric fusion)

Freezing strategy
-----------------
  All embedding parameters and the first *text_freeze_layers* transformer
  blocks are frozen at construction.  Later, ``unfreeze_top_layers(n)``
  re-enables gradients for the final *n* blocks (call from train.py at the
  backbone-unfreeze epoch).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoder(nn.Module):
    """
    Encode retrieved clinical text to a fixed-dimensional embedding.

    Parameters
    ----------
    cfg : dict
        Must contain the following model-section keys:
            text_encoder_model  : str   HuggingFace model ID
            text_proj_dim       : int   output projection dimension
            text_encoder_dropout: float dropout after projection
            text_freeze_layers  : int   BERT layers to keep frozen
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        model_name   = str(cfg.get("text_encoder_model", "emilyalsentzer/Bio_ClinicalBERT"))
        proj_dim     = int(cfg.get("text_proj_dim", 256))
        dropout      = float(cfg.get("text_encoder_dropout", 0.1))
        freeze_n     = int(cfg.get("text_freeze_layers", 10))

        self.bert     = AutoModel.from_pretrained(model_name)
        self.bert_dim = self.bert.config.hidden_size  # 768 for BERT-base

        self.proj = nn.Sequential(
            nn.Linear(self.bert_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self._freeze_layers(freeze_n)

    # ------------------------------------------------------------------
    # Freezing
    # ------------------------------------------------------------------

    def _freeze_layers(self, n: int) -> None:
        """Freeze the BERT embedding table and the first *n* encoder blocks."""
        for p in self.bert.embeddings.parameters():
            p.requires_grad = False
        encoder_layers = self.bert.encoder.layer
        for i in range(min(n, len(encoder_layers))):
            for p in encoder_layers[i].parameters():
                p.requires_grad = False

    def unfreeze_top_layers(self, n_unfreeze: int = 2) -> None:
        """
        Unfreeze the last *n_unfreeze* BERT encoder blocks.

        Call this at the backbone-unfreeze epoch (same epoch as
        ``vision_encoder.unfreeze_all()``) to allow joint fine-tuning.
        """
        encoder_layers = self.bert.encoder.layer
        total          = len(encoder_layers)
        for i in range(max(0, total - n_unfreeze), total):
            for p in encoder_layers[i].parameters():
                p.requires_grad = True

    def unfreeze_all(self) -> None:
        """Unfreeze every BERT parameter including embeddings."""
        for p in self.bert.parameters():
            p.requires_grad = True

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        input_ids      : (B, seq_len) long tensor
        attention_mask : (B, seq_len) long tensor
        token_type_ids : (B, seq_len) long tensor, optional

        Returns
        -------
        (B, text_proj_dim) float tensor — projected [CLS] embedding
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_token = outputs.last_hidden_state[:, 0, :]  # (B, 768)
        return self.proj(cls_token)                      # (B, proj_dim)
