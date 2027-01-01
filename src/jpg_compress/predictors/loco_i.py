"""MED/LOCO-I baseline predictor over shared causal neighborhoods.

Implements the classical median-edge predictor under stable ID ``loco_i`` with
no model bundle (C-ADR-0002, C-ADR-0004, C-ADR-0007, P-ADR-0001, P-ADR-0006).
Neighbors and
boundaries come from the shared causal helper in ``jpg_compress.utils.pixels``;
final predictions use the shared clamp helper.
"""

from typing import Final

import numpy as np

from jpg_compress.predictors.registry import LOCO_I_ID
from jpg_compress.utils.fixedpoint import finalize_prediction, residual as shared_residual
from jpg_compress.utils.pixels import (
    DEFAULT_BIT_DEPTH,
    LEFT,
    NORTH,
    NORTH_EAST,
    NORTH_WEST,
    Cursor,
    SpatialOffset,
    extract_causal_neighborhood,
    extract_causal_plane,
    extract_causal_quad_trusted,
    validate_bit_depth,
)

PREDICTOR_ID: Final = LOCO_I_ID

MED_OFFSETS: Final[tuple[SpatialOffset, ...]] = (
    LEFT,
    NORTH,
    NORTH_WEST,
    NORTH_EAST,
)
"""Standard MED neighbors: left ``a``, north ``b``, north-west ``c`` and north-east ``d``."""


class LocoIPredictor:
    """Concrete MED/LOCO-I predictor implementing the codec protocol.

    Satisfies the injected ``Predictor`` and ``TrustedPredictor`` protocols
    under stable wire ID ``loco_i`` and requires no model bundle.
    """

    predictor_id: Final = PREDICTOR_ID

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Predict one subpixel at ``cursor`` using only causal MED neighbors.

        Returns:
            The clamped integer MED prediction for the subpixel at ``cursor``.
        """
        return predict_pixel(buffer, cursor, bit_depth=bit_depth)

    def predict_trusted(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Predict for codec-validated inputs without revalidation."""
        return _predict_pixel_trusted(buffer, cursor, bit_depth=bit_depth)

    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        """Predict one channel plane in batch (matches :meth:`predict` per position)."""
        return _predict_channel_plane(buffer, channel, bit_depth=bit_depth)


def create_loco_i_predictor(*, bundle: object | None = None) -> LocoIPredictor:
    """Construct the model-free LOCO-I/MED predictor.

    ``bundle`` must be ``None``.

    Raises:
        ValueError: If a model bundle is supplied.
    """
    if bundle is not None:
        raise ValueError("Predictor 'loco_i' does not use a model bundle.")
    return LocoIPredictor()


def residual(actual: int, predicted: int) -> int:
    """Return the shared signed residual ``actual - predicted``."""
    return shared_residual(actual, predicted)


def med_predict(
    left: int,
    north: int,
    north_west: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> int:
    """Compute the clamped integer MED/LOCO-I prediction.

    Applies the MED rule to ``left``, ``north`` and ``north_west`` and clamps
    per C-ADR-0004.
    """
    validate_bit_depth(bit_depth)
    prediction = _med_value(left, north, north_west)
    return finalize_prediction(prediction, bit_depth=bit_depth)


def predict_pixel(
    buffer: np.ndarray,
    cursor: Cursor,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> int:
    """Predict one subpixel at ``cursor`` using only causal neighbors."""
    neighbors = extract_causal_neighborhood(
        buffer,
        cursor,
        MED_OFFSETS,
        bit_depth=bit_depth,
    )
    left, north, north_west, _north_east = neighbors
    return _med_predict_trusted(left, north, north_west, (1 << bit_depth) - 1)


def predict_channel(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Predict one channel plane in batch (matches :func:`predict_pixel` per position)."""
    return _predict_channel_plane(buffer, channel, bit_depth=bit_depth)


def _predict_pixel_trusted(
    buffer: np.ndarray,
    cursor: Cursor,
    *,
    bit_depth: int,
) -> int:
    channel, row, col = cursor
    # Midpoint fallback shared with the causal pixel helper.
    fallback = 1 << (bit_depth - 1)
    left, north, north_west, _north_east = extract_causal_quad_trusted(
        buffer,
        channel,
        row,
        col,
        fallback=fallback,
    )
    return _med_predict_trusted(left, north, north_west, (1 << bit_depth) - 1)


def _med_predict_trusted(
    left: int,
    north: int,
    north_west: int,
    max_sample: int,
) -> int:
    prediction = _med_value(left, north, north_west)
    if prediction < 0:
        return 0
    if prediction > max_sample:
        return max_sample
    return prediction


def _med_value(left: int, north: int, north_west: int) -> int:
    max_ab = left if left >= north else north
    min_ab = north if left >= north else left
    if north_west >= max_ab:
        return min_ab
    if north_west <= min_ab:
        return max_ab
    return left + north - north_west


def _predict_channel_plane(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int,
) -> np.ndarray:
    neighbors = extract_causal_plane(
        buffer,
        channel,
        MED_OFFSETS,
        bit_depth=bit_depth,
    )
    left = neighbors[..., 0]
    north = neighbors[..., 1]
    north_west = neighbors[..., 2]
    return _med_plane(left, north, north_west, bit_depth=bit_depth)


def _med_plane(
    left: np.ndarray,
    north: np.ndarray,
    north_west: np.ndarray,
    *,
    bit_depth: int,
) -> np.ndarray:
    max_ab = np.maximum(left, north)
    min_ab = np.minimum(left, north)
    prediction = np.where(
        north_west >= max_ab,
        min_ab,
        np.where(north_west <= min_ab, max_ab, left + north - north_west),
    )
    return finalize_prediction(prediction, bit_depth=bit_depth)
