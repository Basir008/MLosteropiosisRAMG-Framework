"""
Clinical encoder combining DistilBERT (text) and TabNet (tabular).

Uses gated fusion of the two streams with modality dropout
for multimodal robustness during training.
"""

import logging
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  TabNet block                                                                #
# --------------------------------------------------------------------------- #

class TabNetBlock(nn.Module):
    """
    Simplified TabNet-style feature encoder with step-wise attention.

    3 attention steps, each producing a gated feature transform.
    Returns an embedding and feature importance weights.
    """

    def __init__(self, input_dim: int, out_dim: int) -> None:
        """
        Parameters
        ----------
        input_dim : int
            Number of input tabular features (12).
        out_dim : int
            Output embedding dimension (256).
        """
        super().__init__()
        self.n_steps  = 3
        hidden = 128

        # Shared feature transformer (applied before each step)
        self.shared_fc = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )

        # Per-step attention + transform
        self.step_attn = nn.ModuleList([
            nn.Linear(hidden, input_dim) for _ in range(self.n_steps)
        ])
        self.step_fc = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.BatchNorm1d(hidden),
                nn.GELU(),
            )
            for _ in range(self.n_steps)
        ])

        # Final projection
        self.out_proj = nn.Linear(hidden, out_dim)
        self.norm     = nn.LayerNorm(out_dim)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : torch.Tensor
            (B, input_dim) tabular features.

        Returns
        -------
        Tuple[embedding, feat_importance]
            embedding       : (B, out_dim)
            feat_importance : (B, input_dim) — mean attention across steps
        """
        h = self.shared_fc(x)   # (B, hidden)
        accumulated = torch.zeros_like(h)
        all_attn = []

        for step in range(self.n_steps):
            # Attention over input features
            attn_logits = self.step_attn[step](h)   # (B, input_dim)
            attn = torch.softmax(attn_logits, dim=-1)
            all_attn.append(attn)

            # Masked feature transform
            x_masked = x * attn
            step_out = self.step_fc[step](x_masked)
            accumulated = accumulated + F.relu(step_out)

        embedding = self.norm(self.out_proj(accumulated))
        feat_importance = torch.stack(all_attn, dim=0).mean(0)   # (B, input_dim)
        return embedding, feat_importance


# --------------------------------------------------------------------------- #
#  ClinicalEncoder                                                             #
# --------------------------------------------------------------------------- #

class ClinicalEncoder(nn.Module):
    """
    Multimodal clinical encoder combining DistilBERT and TabNet.

    DistilBERT processes clinical text (max 128 tokens).
    TabNetBlock processes 12 tabular clinical features.
    Gated fusion combines both streams into a 256-d embedding.

    Freezing strategy:
      All BERT params frozen at init → unfrozen last N layers
      at bert_unfreeze_epoch via trainer callback.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        c = config["model"]

        # DistilBERT
        self.tokenizer = AutoTokenizer.from_pretrained(c["bert_model"])
        self.bert = AutoModel.from_pretrained(c["bert_model"])
        self.max_length = c["bert_max_length"]

        if config["training"]["gradient_checkpointing"]:
            try:
                self.bert.enable_gradient_checkpointing()
            except AttributeError:
                pass

        # Freeze all BERT parameters initially
        for param in self.bert.parameters():
            param.requires_grad = False
        logger.info("DistilBERT: all parameters frozen (will unfreeze at epoch %d)",
                    c["bert_unfreeze_epoch"])

        bert_hidden = 768   # DistilBERT hidden size
        out_dim = c["bert_out_dim"]   # 256

        self.bert_proj = nn.Sequential(
            nn.Linear(bert_hidden, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

        # TabNet block
        self.tabnet = TabNetBlock(
            input_dim=c["tabular_input_dim"],
            out_dim=c["tabular_out_dim"],
        )

        # Gated fusion
        self.gate_bert   = nn.Linear(out_dim, out_dim)
        self.gate_tabnet = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

        self.modality_drop_p = c["modality_dropout_prob"]

    def unfreeze_bert(self, n_layers: int = 2) -> None:
        """
        Unfreeze the last n_layers of DistilBERT's transformer.

        DistilBERT has 6 transformer layers (0–5).

        Parameters
        ----------
        n_layers : int
            Number of layers to unfreeze from the end.
        """
        try:
            for layer in self.bert.transformer.layer[-n_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            logger.info("DistilBERT: unfroze last %d transformer layers", n_layers)
        except AttributeError as exc:
            logger.warning("Could not unfreeze BERT layers: %s", exc)

    def forward(
        self,
        tabular: torch.Tensor,
        clinical_texts: List[str],
        training: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        tabular : torch.Tensor
            (B, 12) tabular features (scaled + binary).
        clinical_texts : List[str]
            List of B clinical text strings.
        training : bool
            Whether to apply modality dropout.

        Returns
        -------
        Tuple[fused_emb, feat_importance]
            fused_emb       : (B, 256) clinical embedding
            feat_importance : (B, 12) TabNet feature importance
        """
        device = next(self.bert.parameters()).device

        # ---- BERT stream --------------------------------------------------
        encoded = self.tokenizer(
            clinical_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)

        bert_out = self.bert(**encoded)
        # DistilBERT: last_hidden_state[:,0,:] is the [CLS] token
        cls_repr = bert_out.last_hidden_state[:, 0, :]
        bert_emb = self.bert_proj(cls_repr)   # (B, 256)

        # ---- TabNet stream ------------------------------------------------
        tabnet_emb, feat_importance = self.tabnet(tabular)   # (B, 256)

        # ---- Modality dropout (training only) -----------------------------
        if training and self.training:
            r = torch.rand(1).item()
            if r < self.modality_drop_p:
                bert_emb   = torch.zeros_like(bert_emb)
            elif r < self.modality_drop_p * 2:
                tabnet_emb = torch.zeros_like(tabnet_emb)

        # ---- Gated fusion -------------------------------------------------
        g_b = torch.sigmoid(self.gate_bert(bert_emb))
        g_t = torch.sigmoid(self.gate_tabnet(tabnet_emb))
        fused = self.norm(g_b * bert_emb + g_t * tabnet_emb)

        return fused, feat_importance   # (B,256), (B,12)
