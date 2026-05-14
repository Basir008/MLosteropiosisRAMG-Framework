"""
Radiomics feature extraction using PyRadiomics with a critical 2D→3D
SimpleITK workaround for X-ray images.

Extracts 107 features (firstorder, glcm, glszm, glrlm) per image.
Results are cached as .npy files in the cache directory.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import SimpleITK as sitk
    _SITK_AVAILABLE = True
except ImportError:  # not installed locally — will fallback to zeros at runtime
    sitk = None  # type: ignore[assignment]
    _SITK_AVAILABLE = False

logger = logging.getLogger(__name__)

# Target number of radiomics features
N_RADIOMICS = 107

# PyRadiomics extractor settings
RADIOMICS_SETTINGS = {
    "label": 1,
    "force2D": True,
    "force2DID": 0,
    "minimumROIDimensions": 1,
    "minimumROISize": 10,
    "normalize": True,
    "normalizeScale": 100,
}

RADIOMICS_IMAGE_TYPES = {"Original": {}}

RADIOMICS_FEATURE_CLASSES = {
    "firstorder": [],
    "glcm": [],
    "glszm": [],
    "glrlm": [],
}


# --------------------------------------------------------------------------- #
#  SimpleITK 2D-to-3D workaround                                              #
# --------------------------------------------------------------------------- #

def image_to_sitk_3d(image_path: str):
    """
    Load a 2D X-ray and convert to a fake 3D SimpleITK image.

    PyRadiomics requires 3D images even in force2D mode.
    We add a single z-slice with large z-spacing so force2D can
    extract from slice 0.

    Parameters
    ----------
    image_path : str
        Path to JPEG/PNG/BMP/TIFF image.

    Returns
    -------
    sitk.Image or None if SimpleITK unavailable.
    """
    if not _SITK_AVAILABLE:
        return None
    img = Image.open(image_path).convert("L")
    arr = np.array(img, dtype=np.float32)
    # Normalise to [0, 1000] — simulates HU-like range
    arr = (arr / 255.0) * 1000.0
    arr_3d = arr[np.newaxis, :, :]          # (1, H, W) fake z-dim
    sitk_img = sitk.GetImageFromArray(arr_3d)
    sitk_img.SetSpacing([1.0, 1.0, 10.0])  # large z-spacing
    return sitk_img


def create_mask(sitk_img):
    """
    Create a binary mask using Otsu thresholding.

    Falls back to whole-image mask if Otsu produces an all-zero result
    (can happen for very low-contrast images).

    Parameters
    ----------
    sitk_img : sitk.Image
        3D SimpleITK image.

    Returns
    -------
    sitk.Image
        Binary mask (1 = foreground) with same metadata as sitk_img.
    """
    if not _SITK_AVAILABLE or sitk_img is None:
        return None
    otsu = sitk.OtsuThresholdImageFilter()
    otsu.SetInsideValue(0)
    otsu.SetOutsideValue(1)
    mask = otsu.Execute(sitk_img)
    arr = sitk.GetArrayFromImage(mask)
    if arr.sum() < 100:
        # Fallback: mark the entire volume as foreground
        arr[:] = 1
        mask = sitk.GetImageFromArray(arr)
        mask.CopyInformation(sitk_img)
    return mask


# --------------------------------------------------------------------------- #
#  RadiomicsExtractor                                                          #
# --------------------------------------------------------------------------- #

class RadiomicsExtractor:
    """
    Extracts 107 radiomics features from X-ray images using PyRadiomics.

    Features are cached as per-image .npy files to avoid re-computation.
    """

    def __init__(self) -> None:
        # Import lazily so the class can be instantiated even when
        # pyradiomics is not installed (setup_verify.py will catch this).
        try:
            from radiomics import featureextractor
            self._extractor = featureextractor.RadiomicsFeatureExtractor(
                **RADIOMICS_SETTINGS
            )
            self._extractor.enableImageTypeByName("Original")
            for cls in RADIOMICS_FEATURE_CLASSES:
                self._extractor.enableFeatureClassByName(cls)
        except ImportError:
            logger.warning(
                "pyradiomics not available — extract() will return zeros."
            )
            self._extractor = None

    def _cache_path(self, image_path: str, cache_dir: str) -> Path:
        stem = Path(image_path).stem
        return Path(cache_dir) / f"{stem}_radiomics.npy"

    def extract(self, image_path: str, cache_dir: str) -> np.ndarray:
        """
        Extract 107 radiomics features for a single image.

        Checks cache first. On extraction failure returns zero vector.

        Parameters
        ----------
        image_path : str
        cache_dir : str

        Returns
        -------
        np.ndarray
            Shape (107,) float32 array.
        """
        cache_file = self._cache_path(image_path, cache_dir)
        if cache_file.exists():
            try:
                features = np.load(cache_file)
                if features.shape == (N_RADIOMICS,):
                    return features
            except Exception:
                pass

        if self._extractor is None:
            return np.zeros(N_RADIOMICS, dtype=np.float32)

        try:
            sitk_img = image_to_sitk_3d(image_path)
            mask = create_mask(sitk_img)
            result = self._extractor.execute(sitk_img, mask, label=1)

            # Keep only float features (skip metadata strings)
            feature_values = []
            for key, val in result.items():
                if key.startswith("diagnostics_"):
                    continue
                try:
                    feature_values.append(float(val))
                except (TypeError, ValueError):
                    continue

            arr = np.array(feature_values, dtype=np.float32)

            # Pad or truncate to exactly N_RADIOMICS
            if len(arr) < N_RADIOMICS:
                arr = np.pad(arr, (0, N_RADIOMICS - len(arr)), mode="constant")
            else:
                arr = arr[:N_RADIOMICS]

            # Replace NaN/Inf
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

            # Save to cache
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            np.save(cache_file, arr)
            return arr

        except Exception as exc:
            logger.warning(
                "Radiomics extraction failed for %s: %s", image_path, exc
            )
            return np.zeros(N_RADIOMICS, dtype=np.float32)

    def batch_extract(
        self,
        image_paths: List[str],
        cache_dir: str,
        n_workers: int = 4,
    ) -> Dict[str, np.ndarray]:
        """
        Extract radiomics features for a list of images in parallel.

        Parameters
        ----------
        image_paths : List[str]
        cache_dir : str
        n_workers : int
            ThreadPoolExecutor workers (I/O bound, so >1 is beneficial).

        Returns
        -------
        Dict[str, np.ndarray]
            {image_path: features_array} mapping.
        """
        results: Dict[str, np.ndarray] = {}

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            future_to_path = {
                executor.submit(self.extract, p, cache_dir): p
                for p in image_paths
            }
            with tqdm(
                as_completed(future_to_path),
                total=len(image_paths),
                desc="Extracting radiomics",
                unit="img",
            ) as pbar:
                for future in pbar:
                    path = future_to_path[future]
                    try:
                        results[path] = future.result()
                    except Exception as exc:
                        logger.warning("Batch radiomics failed for %s: %s", path, exc)
                        results[path] = np.zeros(N_RADIOMICS, dtype=np.float32)

        return results
