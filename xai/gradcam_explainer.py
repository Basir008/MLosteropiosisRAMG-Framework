"""
GradCAM explainer for the Swin-Tiny vision encoder.

Generates class-discriminative saliency maps by hooking into
the last Swin transformer block and computing gradient-weighted
activation maps.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

try:
    import cv2
    _CV2_AVAILABLE = True
    _COLORMAP_JET  = cv2.COLORMAP_JET
except ImportError:
    cv2 = None  # type: ignore[assignment]
    _CV2_AVAILABLE = False
    _COLORMAP_JET  = 2   # numeric value equals cv2.COLORMAP_JET

logger = logging.getLogger(__name__)


class GradCAMExplainer:
    """
    GradCAM implementation compatible with Swin-Tiny (timm).

    Hooks the final transformer layer to capture activations
    and gradients for the target class.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer_name: str = "backbone.layers.3.blocks.1",
        device: str = "cpu",
    ) -> None:
        """
        Parameters
        ----------
        model : nn.Module
            OsteoporosisFramework instance (eval mode).
        target_layer_name : str
            Dotted path to the target Swin block.
        device : str
        """
        self.model = model
        self.device = device
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._hook_handles: List = []

        # Locate target layer
        self.target_layer = self._get_layer(model, target_layer_name)
        if self.target_layer is not None:
            self._register_hooks()
            logger.info("GradCAM: hooked layer '%s'", target_layer_name)
        else:
            logger.warning(
                "GradCAM: layer '%s' not found — using last norm layer",
                target_layer_name,
            )
            self._try_fallback_hook(model)

    def _get_layer(self, model: nn.Module, name: str) -> Optional[nn.Module]:
        """Resolve a dotted layer name from the model."""
        parts = name.split(".")
        m = model
        try:
            # Navigate through vision encoder's backbone
            m = model.vision
            for part in parts:
                m = getattr(m, part)
            return m
        except AttributeError:
            return None

    def _try_fallback_hook(self, model: nn.Module) -> None:
        """Hook the last LayerNorm in the vision encoder as fallback."""
        last_norm = None
        for _, m in model.vision.named_modules():
            if isinstance(m, nn.LayerNorm):
                last_norm = m
        if last_norm is not None:
            self.target_layer = last_norm
            self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd_hook(module, inp, out):
            self._activations = out.detach()

        def bwd_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        h1 = self.target_layer.register_forward_hook(fwd_hook)
        h2 = self.target_layer.register_full_backward_hook(bwd_hook)
        self._hook_handles.extend([h1, h2])

    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def generate(
        self,
        batch: dict,
        target_class: Optional[int] = None,
        image_size: int = 224,
    ) -> np.ndarray:
        """
        Generate a GradCAM heatmap for the first image in the batch.

        Parameters
        ----------
        batch : dict
            Single-image batch (B=1).
        target_class : int, optional
            Class index. Defaults to predicted class.
        image_size : int
            Output heatmap size.

        Returns
        -------
        np.ndarray
            (H, W) float32 saliency map in [0, 1].
        """
        self.model.eval()
        self._activations = None
        self._gradients   = None

        self.model.zero_grad()
        out = self.model.forward(batch, self.device)
        logits = out["clf_logits"]

        if target_class is None:
            target_class = int(logits.argmax(dim=-1)[0])

        score = logits[0, target_class]
        score.backward()

        if self._activations is None or self._gradients is None:
            logger.warning("GradCAM: no activations/gradients captured")
            return np.zeros((image_size, image_size), dtype=np.float32)

        # Compute per-channel weights via global average pooling of gradients
        acts = self._activations[0]   # (N, C) or (H, W, C)
        grads = self._gradients[0]

        # Flatten spatial dims if needed
        if acts.dim() == 3:
            acts  = acts.reshape(-1, acts.shape[-1])
            grads = grads.reshape(-1, grads.shape[-1])

        weights = grads.mean(dim=0)   # (C,)
        cam = (weights * acts).sum(dim=-1)   # (N,)

        # Reshape to spatial grid (approximate square)
        N = cam.shape[0]
        side = int(N ** 0.5)
        if side * side < N:
            side += 1
        cam_padded = F.pad(cam, (0, side * side - N))
        cam_2d = cam_padded.reshape(side, side).cpu().numpy()

        cam_2d = np.maximum(cam_2d, 0)
        if cam_2d.max() > 0:
            cam_2d = cam_2d / cam_2d.max()

        if _CV2_AVAILABLE:
            cam_resized = cv2.resize(cam_2d, (image_size, image_size))
        else:
            # PIL-based resize fallback
            cam_uint8 = (cam_2d * 255).clip(0, 255).astype(np.uint8)
            cam_resized_pil = Image.fromarray(cam_uint8).resize(
                (image_size, image_size), resample=Image.BILINEAR
            )
            cam_resized = np.array(cam_resized_pil).astype(np.float32) / 255.0
        return cam_resized.astype(np.float32)

    def overlay_on_image(
        self,
        image: np.ndarray,
        cam: np.ndarray,
        alpha: float = 0.4,
        colormap: int = _COLORMAP_JET,
    ) -> np.ndarray:
        """
        Overlay CAM heatmap on original image.

        Parameters
        ----------
        image : np.ndarray
            (H, W, 3) uint8 RGB image.
        cam : np.ndarray
            (H, W) float32 saliency map.
        alpha : float
            Heatmap blend weight.

        Returns
        -------
        np.ndarray
            (H, W, 3) uint8 blended image.
        """
        if image.dtype != np.uint8:
            image = (image * 255).clip(0, 255).astype(np.uint8)

        if _CV2_AVAILABLE:
            heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), colormap)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            blended = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        else:
            # Matplotlib-based colormap fallback (no cv2 needed)
            import matplotlib.cm as cm
            cmap = cm.get_cmap("jet")
            heatmap = (cmap(cam)[:, :, :3] * 255).astype(np.uint8)
            blended = (
                (1 - alpha) * image.astype(np.float32)
                + alpha * heatmap.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)
        return blended

    def generate_and_save(
        self,
        batch: dict,
        image_np: np.ndarray,
        save_path: str,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Generate CAM, overlay on image, save to PNG, return cam array."""
        cam = self.generate(batch, target_class=target_class)
        overlay = self.overlay_on_image(image_np, cam)
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(save_path)
        return cam
