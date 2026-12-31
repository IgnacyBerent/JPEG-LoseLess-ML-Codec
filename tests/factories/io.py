"""Deterministic temporary image-file factories."""

from pathlib import Path

import numpy as np

from tests.factories.helpers import DEFAULT_SEED
from tests.factories.images import build_image


def write_ppm(path: Path, image: np.ndarray) -> Path:
    """Write a canonical G -> R -> B uint8 image as binary RGB PPM."""
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise ValueError("PPM factory requires an unsigned byte image.")
    if array.ndim == 2:
        rgb = np.repeat(array[:, :, np.newaxis], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 3:
        rgb = array[:, :, [1, 0, 2]]
    else:
        raise ValueError("PPM factory expects shape (height, width) or (height, width, 3).")

    height, width = rgb.shape[:2]
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + np.ascontiguousarray(rgb).tobytes())
    return path


def build_ppm(
    path: Path,
    *,
    height: int = 3,
    width: int = 4,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Build and write a deterministic PPM file with canonical channel handling."""
    image = build_image(height=height, width=width, seed=seed)
    return write_ppm(path, image)
