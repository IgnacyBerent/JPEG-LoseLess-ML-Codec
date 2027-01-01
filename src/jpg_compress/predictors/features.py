"""Shared causal feature contract and builder for all ML predictors.

Implements the shared target and feature contract of C-ADR-0001, C-ADR-0002,
C-ADR-0004, P-ADR-0001, P-ADR-0005 and P-ADR-0006. The supervised target is the
shared MED residual ``actual_pixel - MED_prediction``. Features are strictly
causal integer values extracted through the shared helper in
``jpg_compress.utils.pixels``; current or future pixels, future rows and later
channels are never read.

The stable feature order is the same for every predictor. For a pixel at cursor
``(channel, row, col)`` the vector is ``int64`` with names returned by
``feature_names(channel)``:

1. Six spatial neighbors from ``STANDARD_OFFSETS``: left, north, north-west,
   north-east, two-north, two-left (boundary values use the shared fallback).
2. Three local gradients: ``north_east - north``, ``north - north_west`` and
   ``north_west - left``.
3. Local activity: the sum of the absolute values of the three gradients.
4. Local variance: the integer floor of the population variance over the six
   spatial neighbors, ``(N * sum(x^2) - sum(x)^2) // N^2`` with ``N = 6``.
5. The clamped MED prediction from ``jpg_compress.predictors.loco_i``.
6. Already-decoded previous-channel values at the same coordinate in G -> R -> B
   order: none for G, ``prev_g`` for R, and ``prev_g`` then ``prev_r`` for B.
   Unavailable previous channels have no slots and are never fabricated.

Batch extraction returns shape ``(height, width, len(feature_names(channel)))``
with dtype ``int64`` and equals streaming extraction pixel for pixel.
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
    """Return the ordered feature names available for one channel.

    Args:
        channel: Channel index in G -> R -> B order.

    Returns:
        Feature names in their stable vector order; previous-channel features
        exist only for already-decoded earlier channels.

    Raises:
        ValueError: If ``channel`` is not a valid channel index.
    """
    _validate_channel(channel)
    return (*BASE_FEATURE_NAMES, *PREVIOUS_CHANNEL_FEATURE_NAMES[:channel])


def extract_features(
    buffer: np.ndarray,
    cursor: Cursor,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> tuple[int, ...]:
    """Extract the ordered causal feature vector at ``cursor``.

    Args:
        buffer: Canonical G -> R -> B pixel buffer.
        cursor: Current position ``(channel, row, col)``.
        bit_depth: Declared sample bit depth.

    Returns:
        Integer feature values in ``feature_names(channel)`` order.

    Raises:
        TypeError: If ``buffer`` is not a NumPy array.
        ValueError: If the buffer, cursor or bit depth violates the contract.
    """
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
    """Extract the causal feature plane for every pixel of one channel.

    The result at ``[row, col, index]`` equals
    ``extract_features(buffer, (channel, row, col), bit_depth=bit_depth)[index]``
    for every position, including boundaries.

    Args:
        buffer: Canonical G -> R -> B pixel buffer.
        channel: Channel index in G -> R -> B order.
        bit_depth: Declared sample bit depth.

    Returns:
        An ``int64`` array of shape
        ``(height, width, len(feature_names(channel)))``.

    Raises:
        ValueError: If the buffer, channel or bit depth violates the contract.
    """
    _validate_channel(channel)
    offsets: tuple[CausalOffset, ...] = (
        *STANDARD_OFFSETS,
        *_previous_channel_offsets(channel),
    )
    neighborhood = extract_causal_plane(buffer, channel, offsets, bit_depth=bit_depth)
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
    """Return the shared MED-residual target ``actual - predicted``.

    Args:
        actual: Source sample value at the target subpixel.
        predicted: Clamped MED prediction for the same subpixel.

    Returns:
        The signed integer target value.
    """
    return actual - predicted


def extract_target(
    buffer: np.ndarray,
    cursor: Cursor,
    actual: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> int:
    """Return the streaming shared MED-residual target at ``cursor``.

    Args:
        buffer: Canonical G -> R -> B pixel buffer.
        cursor: Current position ``(channel, row, col)``.
        actual: Source sample value at ``cursor``.
        bit_depth: Declared sample bit depth.

    Returns:
        The signed integer target ``actual - MED_prediction``.

    Raises:
        ValueError: If the buffer, cursor or bit depth violates the contract.
    """
    prediction = predict_pixel(buffer, cursor, bit_depth=bit_depth)
    return med_target(actual, prediction)


def extract_target_plane(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Compute every shared MED-residual target in a channel plane.

    Args:
        buffer: Canonical G -> R -> B pixel buffer holding source samples.
        channel: Channel index in G -> R -> B order.
        bit_depth: Declared sample bit depth.

    Returns:
        An ``int64`` array of shape ``(height, width)`` equal to
        ``actual_pixel - MED_prediction``.

    Raises:
        ValueError: If the buffer, channel or bit depth violates the contract.
    """
    _validate_channel(channel)
    predictions = predict_channel(buffer, channel, bit_depth=bit_depth)
    actual = np.asarray(buffer[..., channel], dtype=np.int64)
    return np.asarray(actual - predictions, dtype=np.int64)


def _validate_channel(channel: int) -> None:
    if not 0 <= channel < CHANNEL_COUNT:
        raise ValueError(f"Channel index must be in [0, {CHANNEL_COUNT}); got {channel}.")


def _previous_channel_offsets(channel: int) -> tuple[CausalOffset, ...]:
    return tuple((previous_channel - channel, 0, 0) for previous_channel in range(channel))


def _integer_variance(values: tuple[int, ...]) -> int:
    count = len(values)
    total = sum(values)
    total_squares = sum(value * value for value in values)
    return (count * total_squares - total * total) // (count * count)


def _variance_plane(spatial: np.ndarray) -> np.ndarray:
    total = np.asarray(spatial.sum(axis=-1, dtype=np.int64), dtype=np.int64)
    total_squares = np.asarray((spatial * spatial).sum(axis=-1, dtype=np.int64), dtype=np.int64)
    variance = (_SPATIAL_FEATURE_COUNT * total_squares - total * total) // _VARIANCE_DENOMINATOR
    return np.asarray(variance, dtype=np.int64)
