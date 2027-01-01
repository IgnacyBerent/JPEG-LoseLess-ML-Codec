"""Shared causal context model and optional causal bias correction.

Implements the shared context model and bias-correction contract of
E-ADR-0004 and E-ADR-0001 with the strictly causal access and shared boundary
fallback of C-ADR-0002 and the deterministic integer rounding of C-ADR-0004.
Context IDs depend only on the four causal neighbors left ``a``, north ``b``,
north-west ``c`` and north-east ``d`` extracted through the shared helper in
``jpg_compress.utils.pixels``; current pixels, future pixels/rows and later
channels are never read.

The default model has stable wire ID ``shared_causal`` and 27 contexts indexed
by ``(q(d - b) + 1) * 9 + (q(b - c) + 1) * 3 + (q(c - a) + 1)`` where the dead
zone quantizer is ``q(v) = -1 if v < -2 else (1 if v > 2 else 0)``. Optional
bias correction keeps a deterministic per-context running residual mean,
disabled by default, and updates identically in encoder and decoder processing
order.
"""

from numbers import Integral
from typing import Final

import numpy as np

from jpg_compress.utils.fixedpoint import round_div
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
    validate_canonical_buffer,
)

CONTEXT_MODEL_ID: Final = "shared_causal"
CONTEXT_COUNT: Final = 27
GRADIENT_DEAD_ZONE: Final = 2
BIAS_RESCALE_THRESHOLD: Final = 256
DEFAULT_BIAS_CORRECTION: Final = False

CONTEXT_OFFSETS: Final[tuple[SpatialOffset, ...]] = (
    LEFT,
    NORTH,
    NORTH_WEST,
    NORTH_EAST,
)


class ContextModel:
    """Shared causal context model with optional per-context bias correction.

    Context computation is immutable and deterministic; only the optional bias
    correction holds per-image running state, which must be reset between
    images with :meth:`reset_bias`.
    """

    context_model_id: Final = CONTEXT_MODEL_ID
    context_count: Final = CONTEXT_COUNT

    def __init__(self, *, bias_correction: bool = DEFAULT_BIAS_CORRECTION) -> None:
        """Initialize the context model.

        Args:
            bias_correction: Whether causal running-mean bias correction is
                enabled. Defaults to disabled.

        Raises:
            TypeError: If ``bias_correction`` is not a boolean.
        """
        if not isinstance(bias_correction, bool):
            raise TypeError(
                f"bias_correction must be a boolean; got {type(bias_correction).__name__}."
            )
        self._bias_correction = bias_correction
        self._bias_sums = [0] * CONTEXT_COUNT
        self._bias_counts = [0] * CONTEXT_COUNT

    @property
    def bias_correction_enabled(self) -> bool:
        """Return whether causal bias correction is enabled."""
        return self._bias_correction

    @property
    def bias_enabled(self) -> bool:
        """Return whether causal bias correction is enabled."""
        return self._bias_correction

    def context_at(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Compute the context ID for one subpixel at ``cursor``.

        Args:
            buffer: Canonical G -> R -> B pixel buffer.
            cursor: Current position ``(channel, row, col)``.
            bit_depth: Declared sample bit depth.

        Returns:
            The context ID in ``[0, 26]``.

        Raises:
            TypeError: If ``buffer`` is not a NumPy array.
            ValueError: If the buffer, cursor or bit depth violates the
                contract.
        """
        return compute_context(buffer, cursor, bit_depth=bit_depth)

    def context_at_trusted(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Compute a context for a codec-validated buffer, cursor and bit depth."""
        channel, row, col = cursor
        fallback = 1 << (bit_depth - 1)
        left, north, north_west, north_east = extract_causal_quad_trusted(
            buffer,
            channel,
            row,
            col,
            fallback=fallback,
        )
        return context_from_neighbors(left, north, north_west, north_east)

    def context_plane(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        """Compute context IDs for every pixel of one channel plane.

        The result at ``[row, col]`` equals
        ``context_at(buffer, (channel, row, col), bit_depth=bit_depth)`` for
        every position, including boundaries.

        Args:
            buffer: Canonical G -> R -> B pixel buffer.
            channel: Channel index in G -> R -> B order.
            bit_depth: Declared sample bit depth.

        Returns:
            An ``int64`` array of shape ``(height, width)`` with context IDs in
            ``[0, 26]``.

        Raises:
            ValueError: If the buffer, channel or bit depth violates the
                contract.
        """
        return compute_context_plane(buffer, channel, bit_depth=bit_depth)

    def bias_estimate(self, context: int) -> int:
        """Return the current running residual mean estimate for ``context``.

        The estimate is ``round_div(sum, count)`` with round-half-away-from-zero,
        and ``0`` while the context count is zero.

        Args:
            context: Context ID in ``[0, 26]``.

        Returns:
            The integer bias estimate for ``context``.

        Raises:
            TypeError: If ``context`` is not an integer or is a boolean.
            ValueError: If ``context`` is outside ``[0, 26]``.
        """
        context_value = _validate_context(context)
        count = self._bias_counts[context_value]
        if count == 0:
            return 0
        return round_div(self._bias_sums[context_value], count)

    def bias_sum(self, context: int) -> int:
        """Return the accumulated raw residual sum for ``context``.

        Args:
            context: Context ID in ``[0, 26]``.

        Returns:
            The current integer residual sum for ``context``.

        Raises:
            TypeError: If ``context`` is not an integer or is a boolean.
            ValueError: If ``context`` is outside ``[0, 26]``.
        """
        return self._bias_sums[_validate_context(context)]

    def bias_count(self, context: int) -> int:
        """Return the accumulated residual count for ``context``.

        Args:
            context: Context ID in ``[0, 26]``.

        Returns:
            The current integer residual count for ``context``.

        Raises:
            TypeError: If ``context`` is not an integer or is a boolean.
            ValueError: If ``context`` is outside ``[0, 26]``.
        """
        return self._bias_counts[_validate_context(context)]

    def apply_bias(self, raw_residual: int, context: int) -> int:
        """Apply encoder-side bias correction to a raw residual.

        When bias correction is disabled the residual is returned unchanged.
        When enabled, returns ``raw_residual - bias_estimate(context)``.

        Args:
            raw_residual: True signed residual before bias correction.
            context: Context ID in ``[0, 26]``.

        Returns:
            The adjusted signed residual to be passed to the residual mapper.

        Raises:
            TypeError: If ``raw_residual`` or ``context`` is not an integer or
                is a boolean.
            ValueError: If ``context`` is outside ``[0, 26]``.
        """
        residual = _require_integer(raw_residual, "raw_residual")
        context_value = _validate_context(context)
        if not self._bias_correction:
            return residual
        return residual - self.bias_estimate(context_value)

    def remove_bias(self, adjusted_residual: int, context: int) -> int:
        """Undo decoder-side bias correction on an adjusted residual.

        When bias correction is disabled the residual is returned unchanged.
        When enabled, returns ``adjusted_residual + bias_estimate(context)``.

        Args:
            adjusted_residual: Signed residual after inverse mapping.
            context: Context ID in ``[0, 26]``.

        Returns:
            The reconstructed raw signed residual.

        Raises:
            TypeError: If ``adjusted_residual`` or ``context`` is not an
                integer or is a boolean.
            ValueError: If ``context`` is outside ``[0, 26]``.
        """
        residual = _require_integer(adjusted_residual, "adjusted_residual")
        context_value = _validate_context(context)
        if not self._bias_correction:
            return residual
        return residual + self.bias_estimate(context_value)

    def update_bias(self, raw_residual: int, context: int) -> None:
        """Update running bias statistics with one true raw residual.

        Updates are no-ops while bias correction is disabled. When enabled,
        ``sum[context] += raw_residual`` and ``count[context] += 1``; once the
        count reaches ``BIAS_RESCALE_THRESHOLD`` (256), the sum is halved with
        round-half-away-from-zero and the count is floored-halved with a
        minimum of one to keep state bounded identically in encoder and
        decoder.

        Args:
            raw_residual: True signed residual before bias correction.
            context: Context ID in ``[0, 26]``.

        Raises:
            TypeError: If ``raw_residual`` or ``context`` is not an integer or
                is a boolean.
            ValueError: If ``context`` is outside ``[0, 26]``.
        """
        residual = _require_integer(raw_residual, "raw_residual")
        context_value = _validate_context(context)
        if not self._bias_correction:
            return
        self._bias_sums[context_value] += residual
        self._bias_counts[context_value] += 1
        if self._bias_counts[context_value] >= BIAS_RESCALE_THRESHOLD:
            self._bias_sums[context_value] = round_div(self._bias_sums[context_value], 2)
            self._bias_counts[context_value] = max(1, self._bias_counts[context_value] // 2)

    def reset_bias(self) -> None:
        """Clear all per-context bias statistics for a fresh image."""
        self._bias_sums = [0] * CONTEXT_COUNT
        self._bias_counts = [0] * CONTEXT_COUNT

    def reset(self) -> None:
        """Clear all per-context bias statistics for a fresh image."""
        self.reset_bias()


def compute_context(
    buffer: np.ndarray,
    cursor: Cursor,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> int:
    """Compute the shared causal context ID at ``cursor``.

    Reads only ``left``, ``north``, ``north_west`` and ``north_east`` through
    the shared causal neighborhood helper.

    Args:
        buffer: Canonical G -> R -> B pixel buffer.
        cursor: Current position ``(channel, row, col)``.
        bit_depth: Declared sample bit depth.

    Returns:
        The context ID in ``[0, 26]``.

    Raises:
        ValueError: If the buffer, cursor or bit depth violates the contract.
    """
    left, north, north_west, north_east = extract_causal_neighborhood(
        buffer,
        cursor,
        CONTEXT_OFFSETS,
        bit_depth=bit_depth,
    )
    return context_from_neighbors(left, north, north_west, north_east)


def compute_context_plane(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Compute shared causal context IDs for one complete channel plane.

    The result at ``[row, col]`` equals
    ``compute_context(buffer, (channel, row, col), bit_depth=bit_depth)`` for
    every position, including boundaries.

    Args:
        buffer: Canonical G -> R -> B pixel buffer.
        channel: Channel index in G -> R -> B order.
        bit_depth: Declared sample bit depth.

    Returns:
        An ``int64`` array of shape ``(height, width)`` with context IDs in
        ``[0, 26]``.

    Raises:
        ValueError: If the buffer, channel or bit depth violates the contract.
    """
    validate_canonical_buffer(buffer, bit_depth=bit_depth)
    neighborhood = extract_causal_plane(
        buffer,
        channel,
        CONTEXT_OFFSETS,
        bit_depth=bit_depth,
    )
    left = neighborhood[..., 0]
    north = neighborhood[..., 1]
    north_west = neighborhood[..., 2]
    north_east = neighborhood[..., 3]
    q1 = _quantize_gradient_plane(north_east - north)
    q2 = _quantize_gradient_plane(north - north_west)
    q3 = _quantize_gradient_plane(north_west - left)
    context = (q1 + 1) * 9 + (q2 + 1) * 3 + (q3 + 1)
    return np.asarray(context, dtype=np.int64)


def context_from_neighbors(
    left: int,
    north: int,
    north_west: int,
    north_east: int,
) -> int:
    """Compute the default quantized-gradient context ID from causal neighbors.

    Uses ``D1 = north_east - north``, ``D2 = north - north_west`` and
    ``D3 = north_west - left`` with dead-zone quantization ``[-2, 2] -> 0``.

    Args:
        left: Causal left neighbor ``a``.
        north: Causal north neighbor ``b``.
        north_west: Causal north-west neighbor ``c``.
        north_east: Causal north-east neighbor ``d``.

    Returns:
        The context ID in ``[0, 26]``.
    """
    d1 = north_east - north
    d2 = north - north_west
    d3 = north_west - left
    q1 = -1 if d1 < -GRADIENT_DEAD_ZONE else (1 if d1 > GRADIENT_DEAD_ZONE else 0)
    q2 = -1 if d2 < -GRADIENT_DEAD_ZONE else (1 if d2 > GRADIENT_DEAD_ZONE else 0)
    q3 = -1 if d3 < -GRADIENT_DEAD_ZONE else (1 if d3 > GRADIENT_DEAD_ZONE else 0)
    return (q1 + 1) * 9 + (q2 + 1) * 3 + (q3 + 1)


def quantize_gradient(value: int) -> int:
    """Quantize a local gradient with the shared dead zone ``[-2, 2]``.

    Args:
        value: Integer gradient value.

    Returns:
        ``-1`` when ``value < -2``, ``1`` when ``value > 2`` and ``0``
        otherwise.
    """
    if value < -GRADIENT_DEAD_ZONE:
        return -1
    if value > GRADIENT_DEAD_ZONE:
        return 1
    return 0


def _quantize_gradient_plane(values: np.ndarray) -> np.ndarray:
    quantized = np.where(
        values < -GRADIENT_DEAD_ZONE,
        -1,
        np.where(values > GRADIENT_DEAD_ZONE, 1, 0),
    )
    return np.asarray(quantized, dtype=np.int64)


def _require_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
    return int(value)


def _validate_context(context: object) -> int:
    value = _require_integer(context, "context")
    if not 0 <= value < CONTEXT_COUNT:
        raise ValueError(f"Context ID must be in [0, {CONTEXT_COUNT - 1}]; got {value}.")
    return value
