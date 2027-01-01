"""Shared causal feature contract and builder for ML predictors.

Implements the shared target and feature contract of P-ADR-0006 with C-ADR-0002
causal access, C-ADR-0004 deterministic integer values and P-ADR-0001 method
selection. Features come from the shared causal helper only; feature order and
names are defined by ``feature_names(channel)``.
"""

from typing import Final

import numpy as np

from jpg_compress.predictors.loco_i import (
    _med_predict_trusted,
    predict_channel,
    predict_pixel,
)
from jpg_compress.utils.pixels import (
    CHANNEL_COUNT,
    DEFAULT_BIT_DEPTH,
    STANDARD_OFFSETS,
    CausalOffset,
    Cursor,
    extract_causal_neighborhood,
    extract_causal_plane,
)

FEATURE_CONTRACT_VERSION: Final = "v1"
TARGET_CONTRACT: Final = "actual_pixel - MED_prediction"
FEATURE_DTYPE: Final = np.dtype(np.int64)

SPATIAL_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "spatial_left",
    "spatial_north",
    "spatial_north_west",
    "spatial_north_east",
    "spatial_two_north",
    "spatial_two_left",
)
GRADIENT_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "gradient_ne",
    "gradient_nw",
    "gradient_w",
)
ACTIVITY_FEATURE_NAME: Final = "activity"
VARIANCE_FEATURE_NAME: Final = "local_variance"
MED_FEATURE_NAME: Final = "med_prediction"
BASE_FEATURE_NAMES: Final[tuple[str, ...]] = (
    *SPATIAL_FEATURE_NAMES,
    *GRADIENT_FEATURE_NAMES,
    ACTIVITY_FEATURE_NAME,
    VARIANCE_FEATURE_NAME,
    MED_FEATURE_NAME,
)
PREVIOUS_CHANNEL_FEATURE_NAMES: Final[tuple[str, ...]] = ("prev_g", "prev_r")

_SPATIAL_FEATURE_COUNT: Final = len(SPATIAL_FEATURE_NAMES)
_VARIANCE_DENOMINATOR: Final = _SPATIAL_FEATURE_COUNT * _SPATIAL_FEATURE_COUNT


def feature_names(channel: int) -> tuple[str, ...]:
    """Return the ordered feature names for one channel.

    Previous-channel features exist only for already-decoded earlier channels.

    Raises:
        ValueError: If ``channel`` is not a valid channel index.
    """
    _validate_channel(channel)
    # Channel 0 has no slot, R gets prev_g, B gets prev_g followed by prev_r.
    return (*BASE_FEATURE_NAMES, *PREVIOUS_CHANNEL_FEATURE_NAMES[:channel])


def extract_features(
    buffer: np.ndarray,
    cursor: Cursor,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> tuple[int, ...]:
    """Extract the ordered causal feature vector at ``cursor``."""
    spatial = extract_causal_neighborhood(
        buffer,
        cursor,
        STANDARD_OFFSETS,
        bit_depth=bit_depth,
    )
    channel, row, col = cursor
    return _features_from_spatial(buffer, channel, row, col, spatial, bit_depth)


def _features_from_spatial(
    buffer: np.ndarray,
    channel: int,
    row: int,
    col: int,
    spatial: tuple[int, ...],
    bit_depth: int,
) -> tuple[int, ...]:
    left, north, north_west, north_east, two_north, two_left = spatial
    gradient_ne = north_east - north
    gradient_nw = north - north_west
    gradient_w = north_west - left
    activity = abs(gradient_ne) + abs(gradient_nw) + abs(gradient_w)
    variance = _integer_variance(spatial)
    med_value = _med_predict_trusted(left, north, north_west, (1 << bit_depth) - 1)
    previous = tuple(int(buffer[row, col, previous_channel]) for previous_channel in range(channel))
    return (
        left,
        north,
        north_west,
        north_east,
        two_north,
        two_left,
        gradient_ne,
        gradient_nw,
        gradient_w,
        activity,
        variance,
        med_value,
        *previous,
    )


def extract_feature_plane(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Extract the causal feature plane for one channel.

    Returns an ``int64`` array of shape
    ``(height, width, len(feature_names(channel)))`` and matches
    :func:`extract_features` pixel for pixel.
    """
    _validate_channel(channel)
    offsets: tuple[CausalOffset, ...] = (
        *STANDARD_OFFSETS,
        *_previous_channel_offsets(channel),
    )
    neighborhood = extract_causal_plane(buffer, channel, offsets, bit_depth=bit_depth)
    # Leading columns are spatial neighbors; the tail holds previous channels.
    spatial = neighborhood[..., :_SPATIAL_FEATURE_COUNT]
    left = spatial[..., 0]
    north = spatial[..., 1]
    north_west = spatial[..., 2]
    north_east = spatial[..., 3]
    gradient_ne = north_east - north
    gradient_nw = north - north_west
    gradient_w = north_west - left
    activity = np.abs(gradient_ne) + np.abs(gradient_nw) + np.abs(gradient_w)
    variance = _variance_plane(spatial)
    med_values = predict_channel(buffer, channel, bit_depth=bit_depth)
    columns = [spatial[..., index] for index in range(_SPATIAL_FEATURE_COUNT)]
    columns.extend((gradient_ne, gradient_nw, gradient_w, activity, variance, med_values))
    previous = neighborhood[..., _SPATIAL_FEATURE_COUNT:]
    columns.extend(previous[..., index] for index in range(channel))
    return np.asarray(np.stack(columns, axis=-1), dtype=FEATURE_DTYPE)


def med_target(actual: int, predicted: int) -> int:
    """Return the shared MED-residual target ``actual - predicted``."""
    return actual - predicted


def extract_target(
    buffer: np.ndarray,
    cursor: Cursor,
    actual: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> int:
    """Return the streaming shared MED-residual target at ``cursor``."""
    prediction = predict_pixel(buffer, cursor, bit_depth=bit_depth)
    return med_target(actual, prediction)


def extract_target_plane(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Compute every shared MED-residual target in one channel plane."""
    _validate_channel(channel)
    predictions = predict_channel(buffer, channel, bit_depth=bit_depth)
    actual = np.asarray(buffer[..., channel], dtype=np.int64)
    return np.asarray(actual - predictions, dtype=np.int64)


def _validate_channel(channel: int) -> None:
    if not 0 <= channel < CHANNEL_COUNT:
        raise ValueError(f"Channel index must be in [0, {CHANNEL_COUNT}); got {channel}.")


def _previous_channel_offsets(channel: int) -> tuple[CausalOffset, ...]:
    # Negative channel delta addresses an earlier decoded channel at the same pixel.
    return tuple((previous_channel - channel, 0, 0) for previous_channel in range(channel))


def _integer_variance(values: tuple[int, ...]) -> int:
    count = len(values)
    total = sum(values)
    total_squares = sum(value * value for value in values)
    # N * sum(x**2) - (sum x)**2 equals N**2 * population variance; floor divide.
    return (count * total_squares - total * total) // (count * count)


def _variance_plane(spatial: np.ndarray) -> np.ndarray:
    total = np.asarray(spatial.sum(axis=-1, dtype=np.int64), dtype=np.int64)
    total_squares = np.asarray((spatial * spatial).sum(axis=-1, dtype=np.int64), dtype=np.int64)
    # Integer floor of the N=6 population variance; no floating-point division.
    variance = (_SPATIAL_FEATURE_COUNT * total_squares - total * total) // _VARIANCE_DENOMINATOR
    return np.asarray(variance, dtype=np.int64)
