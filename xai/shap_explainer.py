"""
SHAP explainer for the tabular clinical encoder (TabNetBlock).

Uses DeepExplainer or KernelExplainer to compute SHAP values
for the 12 clinical features, identifying which features drive
each prediction.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "age", "menopause_age", "bmi", "calcium_intake",
    "vitamin_d", "t_score_prior",
    "gender", "diabetes", "thyroidism",
    "fracture_history", "smoking", "alcohol",
]


class SHAPExplainer:
    """
    SHAP-based feature importance for tabular clinical features.

    Wraps the clinical encoder's TabNet block to compute
    SHAP values for the 12-dimensional tabular input.
    """

    def __init__(
        self,
        model: nn.Module,
        background_data: torch.Tensor,
        device: str = "cpu",
        n_background: int = 50,
    ) -> None:
        """
        Parameters
        ----------
        model : nn.Module
            OsteoporosisFramework instance.
        background_data : torch.Tensor
            (N, 12) background tabular samples for SHAP baseline.
        device : str
        n_background : int
            Number of background samples to subsample.
        """
        self.model  = model
        self.device = device

        # Subsample background
        idx = np.random.choice(
            len(background_data),
            size=min(n_background, len(background_data)),
            replace=False,
        )
        self.background = background_data[idx].to(device)
        self._shap_explainer = None
        self._build_explainer()

    def _tabular_predict(self, tabular_np: np.ndarray) -> np.ndarray:
        """Wrap model forward for tabular-only SHAP scoring."""
        tabular_t = torch.tensor(tabular_np, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            # Produce a dummy text list
            B = tabular_t.shape[0]
            texts = ["clinical note"] * B
            emb, _ = self.model.clinical(tabular_t, texts, training=False)
            logits = self.model.clf_head(
                self.model.fusion(
                    torch.zeros(B, 512, device=self.device),
                    torch.zeros(B, 1, 768, device=self.device),
                    emb,
                    torch.zeros(B, 256, device=self.device),
                    training=False,
                )
            )
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs

    def _build_explainer(self) -> None:
        """Build KernelExplainer with background data."""
        try:
            import shap
            bg_np = self.background.cpu().numpy()
            self._shap_explainer = shap.KernelExplainer(
                self._tabular_predict,
                bg_np,
                link="identity",
            )
            logger.info("SHAP KernelExplainer initialised on %d background samples",
                        len(bg_np))
        except ImportError:
            logger.warning("shap package not available — SHAP values will be zeros")
        except Exception as exc:
            logger.warning("SHAP explainer build failed: %s", exc)

    def explain(
        self,
        tabular: torch.Tensor,
        n_samples: int = 100,
    ) -> np.ndarray:
        """
        Compute SHAP values for a batch of tabular inputs.

        Parameters
        ----------
        tabular : torch.Tensor
            (B, 12) tabular features.
        n_samples : int
            Number of Kernel SHAP samples (trade-off: accuracy vs speed).

        Returns
        -------
        np.ndarray
            (B, 12, 3) SHAP values — per feature, per class.
        """
        if self._shap_explainer is None:
            return np.zeros((len(tabular), 12, 3), dtype=np.float32)

        try:
            tab_np = tabular.cpu().numpy()
            shap_vals = self._shap_explainer.shap_values(
                tab_np, nsamples=n_samples, silent=True
            )
            # shap_vals: list of 3 arrays each (B, 12)
            if isinstance(shap_vals, list):
                return np.stack(shap_vals, axis=-1)   # (B, 12, 3)
            return shap_vals
        except Exception as exc:
            logger.warning("SHAP explain failed: %s", exc)
            return np.zeros((len(tabular), 12, 3), dtype=np.float32)

    def top_features(
        self,
        shap_values: np.ndarray,
        class_idx: int = 2,
        top_k: int = 5,
    ) -> List[Dict]:
        """
        Return top-k features by absolute SHAP value for a given class.

        Parameters
        ----------
        shap_values : np.ndarray
            (B, 12, 3) SHAP values.
        class_idx : int
            Target class (0/1/2).
        top_k : int

        Returns
        -------
        List[Dict]
            [{'feature': name, 'shap': value}, ...]
        """
        # Mean over batch
        mean_shap = shap_values[:, :, class_idx].mean(axis=0)   # (12,)
        ranked = np.argsort(np.abs(mean_shap))[::-1]
        return [
            {
                "feature": FEATURE_NAMES[i],
                "shap":    float(mean_shap[i]),
                "abs_shap": float(abs(mean_shap[i])),
            }
            for i in ranked[:top_k]
        ]

    def plot_summary(
        self,
        shap_values: np.ndarray,
        tabular: np.ndarray,
        class_idx: int = 2,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Generate a SHAP beeswarm/bar summary plot.

        Parameters
        ----------
        shap_values : (B, 12, 3)
        tabular : (B, 12) raw feature values
        class_idx : int
        save_path : str, optional
        """
        try:
            import shap
            sv_cls = shap_values[:, :, class_idx]
            expl = shap.Explanation(
                values=sv_cls,
                data=tabular,
                feature_names=FEATURE_NAMES,
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            shap.plots.bar(expl, max_display=12, show=False)
            plt.tight_layout()
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches="tight")
                logger.info("SHAP plot saved to %s", save_path)
            plt.close(fig)
        except Exception as exc:
            logger.warning("SHAP plot failed: %s", exc)
