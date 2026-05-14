"""
Cross-modal attention fusion module.

Performs bidirectional cross-attention between vision tokens
and clinical embeddings, then gates and fuses with KG embedding
to produce a unified (B, 512) multimodal representation.
"""

import logging
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CrossModalFusion(nn.Module):
    """
    Cross-modal fusion via Multi-Head Attention + gated combination.

    Two attention operations:
      v→c: vision tokens attend to clinical context
      c→v: clinical attends to vision tokens

    Final: gated(vision_attended, clinical_attended) + KG → 512-d output.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        c = config["model"]

        fusion_dim   = c["fusion_dim"]          # 512
        vision_dim   = c["vision_embed_dim"]     # 768
        vision_proj  = c["vision_proj_dim"]      # 512
        clinical_dim = c["bert_out_dim"]         # 256
        kg_out_dim   = c["kg_out_dim"]           # 256
        n_heads      = c["fusion_heads"]         # 8
        dropout      = c["fusion_dropout"]       # 0.1

        # Projection of vision patch tokens from backbone dim to fusion_dim
        self.vision_token_proj = nn.Linear(vision_dim, fusion_dim)
        # Projection of globally pooled vision from proj_dim to fusion_dim
        self.vision_pool_proj  = nn.Linear(vision_proj, fusion_dim)
        # Projection of clinical embedding to fusion_dim
        self.clinical_proj     = nn.Linear(clinical_dim, fusion_dim)

        # Cross-attention: vision tokens ← clinical context
        self.cross_attn_v2c = nn.MultiheadAttention(
            embed_dim=fusion_dim, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )
        # Cross-attention: clinical ← vision tokens
        self.cross_attn_c2v = nn.MultiheadAttention(
            embed_dim=fusion_dim, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )

        self.ln_v = nn.LayerNorm(fusion_dim)
        self.ln_c = nn.LayerNorm(fusion_dim)

        # Gating weights
        self.gate_v = nn.Linear(fusion_dim, fusion_dim)
        self.gate_c = nn.Linear(fusion_dim, fusion_dim)

        # Final projection: fused(512) + kg(256) → 512
        self.final_proj = nn.Sequential(
            nn.Linear(fusion_dim + kg_out_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        self.modality_drop_p = c["modality_dropout_prob"]

        logger.info(
            "CrossModalFusion: heads=%d, fusion_dim=%d, dropout=%.2f",
            n_heads, fusion_dim, dropout,
        )

    def forward(
        self,
        vision_pooled: torch.Tensor,
        vision_tokens: torch.Tensor,
        clinical_emb: torch.Tensor,
        kg_emb: torch.Tensor,
        training: bool = True,
    ) -> torch.Tensor:
        """
        Fuse all modality representations.

        Parameters
        ----------
        vision_pooled : torch.Tensor
            (B, 512) globally pooled vision embedding.
        vision_tokens : torch.Tensor
            (B, N, 768) spatial patch token sequence.
        clinical_emb : torch.Tensor
            (B, 256) clinical (BERT+TabNet) embedding.
        kg_emb : torch.Tensor
            (B, 256) KG patient node embedding.
        training : bool
            Whether to apply modality dropout.

        Returns
        -------
        torch.Tensor
            (B, 512) fused multimodal representation.
        """
        # Project all inputs to fusion_dim
        v_tokens = self.vision_token_proj(vision_tokens)   # (B, N, 512)
        v_pool   = self.vision_pool_proj(vision_pooled).unsqueeze(1)  # (B, 1, 512)
        c_emb    = self.clinical_proj(clinical_emb).unsqueeze(1)      # (B, 1, 512)

        # Modality dropout on clinical stream
        if training and self.training:
            r = torch.rand(1).item()
            if r < self.modality_drop_p:
                c_emb = torch.zeros_like(c_emb)

        # Cross-attention: vision tokens attend to clinical context
        v_attended, _ = self.cross_attn_v2c(
            query=v_tokens, key=c_emb, value=c_emb
        )
        v_attended = self.ln_v(v_tokens + v_attended)       # (B, N, 512)
        v_pooled_attended = v_attended.mean(dim=1)          # (B, 512)

        # Cross-attention: clinical attends to vision tokens
        c_attended, _ = self.cross_attn_c2v(
            query=c_emb, key=v_tokens, value=v_tokens
        )
        c_attended = self.ln_c(c_emb + c_attended).squeeze(1)  # (B, 512)

        # Gated combination
        g_v = torch.sigmoid(self.gate_v(v_pooled_attended))
        g_c = torch.sigmoid(self.gate_c(c_attended))
        fused = g_v * v_pooled_attended + g_c * c_attended   # (B, 512)

        # Concatenate KG embedding and project to final dim
        combined = torch.cat([fused, kg_emb], dim=-1)        # (B, 768)
        return self.final_proj(combined)                      # (B, 512)
