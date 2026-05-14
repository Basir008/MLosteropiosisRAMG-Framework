"""
Knowledge graph encoder using FastRGCNConv.

FastRGCNConv with num_bases=6 reduces R-GCN parameters by ~50%
compared to full R-GCN, making it feasible on T4 (16GB VRAM).

Architecture:
  1. Inject fused vision+clinical representation into patient node (idx 0)
  2. 3-layer R-GCN with BatchNorm + ReLU
  3. Extract patient node embedding per graph
"""

import logging
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import FastRGCNConv
from torch_geometric.utils import dropout_edge

logger = logging.getLogger(__name__)

# N_NODES must match kg_builder.N_NODES = 18
_N_NODES = 18


class KGEncoder(nn.Module):
    """
    Relational GCN encoder for patient-specific knowledge graphs.

    Uses FastRGCNConv (basis decomposition) to keep VRAM consumption low.
    Patient node is enriched with fused vision+clinical features before
    graph message passing.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        c = config["model"]

        self.node_dim     = c["kg_node_dim"]       # 64
        self.n_relations  = c["kg_num_relations"]  # 12
        self.n_bases      = c["kg_num_bases"]      # 6
        self.edge_drop_p  = c["kg_edge_dropout"]   # 0.1

        # Project fused (vision_proj_dim + bert_out_dim) → kg_node_dim
        fused_dim = c["vision_proj_dim"] + c["bert_out_dim"]  # 512+256=768
        self.patient_proj = nn.Linear(fused_dim, self.node_dim)

        # 3-layer FastRGCNConv: 64 → 256 → 256 → 256
        self.conv1 = FastRGCNConv(
            self.node_dim, c["kg_hidden_dim"],
            self.n_relations, num_bases=self.n_bases,
        )
        self.conv2 = FastRGCNConv(
            c["kg_hidden_dim"], c["kg_hidden_dim"],
            self.n_relations, num_bases=self.n_bases,
        )
        self.conv3 = FastRGCNConv(
            c["kg_hidden_dim"], c["kg_out_dim"],
            self.n_relations, num_bases=self.n_bases,
        )

        self.bn1 = nn.BatchNorm1d(c["kg_hidden_dim"])
        self.bn2 = nn.BatchNorm1d(c["kg_hidden_dim"])
        self.bn3 = nn.BatchNorm1d(c["kg_out_dim"])

        logger.info(
            "KGEncoder: FastRGCNConv x3, num_bases=%d, edge_drop=%.2f",
            self.n_bases, self.edge_drop_p,
        )

    def inject_patient_features(
        self,
        kg_batch: Batch,
        vision_emb: torch.Tensor,
        clinical_emb: torch.Tensor,
    ) -> Batch:
        """
        Replace patient node features with the fused multimodal embedding.

        Patient node index within each graph is always 0.
        In a batched graph of B graphs, patient nodes are at
        indices 0, N_NODES, 2*N_NODES, …

        Parameters
        ----------
        kg_batch : Batch
        vision_emb : torch.Tensor
            (B, 512)
        clinical_emb : torch.Tensor
            (B, 256)

        Returns
        -------
        Batch
            Mutated batch with updated patient node features.
        """
        fused = torch.cat([vision_emb, clinical_emb], dim=-1)  # (B, 768)
        patient_feat = self.patient_proj(fused)                 # (B, 64)

        # Patient node for graph i is at position i * _N_NODES + 0
        B = kg_batch.num_graphs
        patient_indices = torch.arange(B, device=kg_batch.x.device) * _N_NODES
        kg_batch.x[patient_indices] = patient_feat
        return kg_batch

    def forward(
        self,
        kg_batch: Batch,
        vision_emb: torch.Tensor,
        clinical_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode knowledge graphs and return patient node embeddings.

        Parameters
        ----------
        kg_batch : Batch
            Batched PyG graph (from Batch.from_data_list).
        vision_emb : torch.Tensor
            (B, 512)
        clinical_emb : torch.Tensor
            (B, 256)

        Returns
        -------
        torch.Tensor
            (B, 256) patient node embeddings after 3-layer R-GCN.
        """
        kg_batch = self.inject_patient_features(kg_batch, vision_emb, clinical_emb)

        x          = kg_batch.x          # (B*N_NODES, 64)
        edge_index = kg_batch.edge_index  # (2, E)
        edge_type  = kg_batch.edge_type   # (E,)

        # Weight-biased edge dropout during training
        if self.training and self.edge_drop_p > 0:
            edge_index, edge_mask = dropout_edge(
                edge_index, p=self.edge_drop_p, training=True
            )
            edge_type = edge_type[edge_mask]

        # 3-layer R-GCN
        x1 = F.relu(self.bn1(self.conv1(x, edge_index, edge_type)))
        x2 = F.relu(self.bn2(self.conv2(x1, edge_index, edge_type)))
        x3 = F.relu(self.bn3(self.conv3(x2, edge_index, edge_type)))

        # Extract patient node embedding for each graph in batch
        patient_indices = (
            torch.arange(kg_batch.num_graphs, device=x3.device) * _N_NODES
        )
        return x3[patient_indices]   # (B, 256)
