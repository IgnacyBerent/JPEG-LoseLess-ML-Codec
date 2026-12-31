"""Interface for pixel predictors.

Predictors operate on integer pixel arrays.  Both encoding and decoding
must be strictly causal: at pixel (row, col, channel) only pixels that have
already been reconstructed by the decoder may be used as input.
"""

from typing import Protocol

import numpy as np


class Predictor(Protocol):
    name: str

    def encode_residuals(self, image: np.ndarray) -> np.ndarray:
        """Return residuals (actual - predicted) for the image."""
        ...

    def decode_residuals(self, residuals: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        """Reconstruct the image from residuals using the same causality rules."""
        ...
