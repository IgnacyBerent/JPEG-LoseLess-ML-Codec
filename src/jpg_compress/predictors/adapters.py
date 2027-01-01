"""Explicit adapters from public predictors to trusted codec contracts.

Public-only predictors such as test stubs keep their validated ``predict``
entry point; the adapter exposes ``predict_trusted`` by delegating to that
public method instead of runtime capability probing (C-ADR-0001, C-ADR-0007).
"""

import numpy as np

from jpg_compress.predictors.base import Predictor
from jpg_compress.utils.pixels import DEFAULT_BIT_DEPTH, Cursor


class PublicPredictorAdapter:
    """Adapt a public ``Predictor`` to the ``TrustedPredictor`` contract."""

    def __init__(self, predictor: Predictor) -> None:
        """Bind the public predictor whose validated operations are delegated."""
        self._predictor = predictor

    @property
    def predictor_id(self) -> str:
        """Return the wrapped predictor's stable wire ID."""
        return self._predictor.predictor_id

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Predict one subpixel through the wrapped public implementation."""
        return self._predictor.predict(buffer, cursor, bit_depth=bit_depth)

    def predict_trusted(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Delegate the trusted hot path to the wrapped public prediction."""
        return self._predictor.predict(buffer, cursor, bit_depth=bit_depth)

    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        """Predict one channel plane through the wrapped public implementation."""
        return self._predictor.predict_channel(buffer, channel, bit_depth=bit_depth)
