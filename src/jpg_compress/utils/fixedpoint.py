"""Deterministic integer and fixed-point primitives for deployed inference.

Implements the shared deterministic numeric path required by C-ADR-0004 for
predictors injected under C-ADR-0001 and the selected ML predictors of
P-ADR-0001 and P-ADR-0006. Encoder batch paths and decoder sequential paths
must call these helpers so predictions are bit-identical.

No floating-point arithmetic is used or permitted here. Rounding uses
round-half-away-from-zero: for ``shift > 0``,
``x >= 0 -> (x + (1 << (shift - 1))) >> shift`` and
``x < 0 -> -(((-x) + (1 << (shift - 1))) >> shift)``; ``shift == 0`` returns
``x``. Division by a positive denominator rounds half away from zero with the
same tie rule.

Signed Q-format values are stored in a signed ``bits``-bit integer
(default ``int32``) with ``fractional_bits`` binary fractional bits; values
that do not fit the signed width saturate to the minimum or maximum representable
value. NumPy array paths compute in ``int64`` and require input values,
left-shifts, right-shift offsets and intermediate sums to remain within signed
``int64`` unless a narrower/in-range precondition is documented on the helper.
Scalar Python ``int`` paths are exact with arbitrary precision, and bounded
saturation or ``OverflowError`` checks apply where an explicit width is
required.
"""

from collections.abc import Sequence
from typing import Final, overload

import numpy as np

INT32_MIN: Final = -(1 << 31)
INT32_MAX: Final = (1 << 31) - 1
INT64_MIN: Final = -(1 << 63)
INT64_MAX: Final = (1 << 63) - 1

_INT64_BITS: Final = 64
_MAX_ARRAY_SHIFT: Final = 62
_BATCH_MIN_DIMENSIONS: Final = 2


@overload
def clamp_integer(value: int, lower: int, upper: int) -> int: ...


@overload
def clamp_integer(value: np.ndarray, lower: int, upper: int) -> np.ndarray: ...


def clamp_integer(
    value: int | np.ndarray,
    lower: int,
    upper: int,
) -> int | np.ndarray:
    """Clamp an integer scalar or integer NumPy array to ``[lower, upper]``.

    Args:
        value: Integer scalar or integer-dtype NumPy array.
        lower: Inclusive lower bound.
        upper: Inclusive upper bound.

    Returns:
        The clamped integer scalar, or an ``int64`` array when ``value`` is an
        array.

    Raises:
        TypeError: If an array input does not have an integer dtype.
        ValueError: If ``lower > upper``.
        OverflowError: If array bounds do not fit in signed ``int64``.
    """
    if lower > upper:
        raise ValueError(f"Invalid clamp bounds: lower {lower} exceeds upper {upper}.")
    if isinstance(value, np.ndarray):
        return _clamp_array(value, lower, upper)
    return _clamp_scalar(value, lower, upper)


@overload
def round_rshift(value: int, shift: int) -> int: ...


@overload
def round_rshift(value: np.ndarray, shift: int) -> np.ndarray: ...


def round_rshift(value: int | np.ndarray, shift: int) -> int | np.ndarray:
    """Round a right-shift by ``shift`` bits half away from zero.

    This is the single shared rounding rule of C-ADR-0004. For ``shift > 0``,
    non-negative values use ``(x + (1 << (shift - 1))) >> shift`` and negative
    values use ``-(((-x) + (1 << (shift - 1))) >> shift)``. Exact half ties
    round away from zero; ``shift == 0`` returns ``value`` unchanged.

    Args:
        value: Integer scalar or integer-dtype NumPy array to round.
        shift: Number of bits to shift; must be non-negative.

    Returns:
        The rounded integer scalar, or an ``int64`` array when ``value`` is an
        array.

    Raises:
        TypeError: If an array input does not have an integer dtype.
        ValueError: If ``shift`` is negative.
        OverflowError: If an array input uses ``shift >= 63`` or intermediate
            values leave signed ``int64``.
    """
    _validate_shift(shift)
    if isinstance(value, np.ndarray):
        return _round_rshift_array(value, shift)
    return _round_rshift_scalar(value, shift)


def round_div(numerator: int, denominator: int) -> int:
    """Divide integers rounding exact half ties away from zero.

    Uses the same round-half-away-from-zero rule as :func:`round_rshift`. For
    power-of-two denominators ``denominator == 1 << shift`` the result equals
    ``round_rshift(numerator, shift)``.

    Args:
        numerator: Signed integer dividend.
        denominator: Positive integer divisor.

    Returns:
        The rounded integer quotient.

    Raises:
        ValueError: If ``denominator`` is not positive.
    """
    if denominator <= 0:
        raise ValueError(f"Denominator must be positive; got {denominator}.")
    magnitude = -numerator if numerator < 0 else numerator
    rounded = (2 * magnitude + denominator) // (2 * denominator)
    return -rounded if numerator < 0 else rounded


@overload
def saturate_signed(value: int, bits: int) -> int: ...


@overload
def saturate_signed(value: np.ndarray, bits: int) -> np.ndarray: ...


def saturate_signed(value: int | np.ndarray, bits: int) -> int | np.ndarray:
    """Saturate an integer scalar or array to a signed ``bits``-bit range.

    The representable range is ``[-(1 << (bits - 1)), (1 << (bits - 1)) - 1]``.
    Values below or above the range clamp to the corresponding endpoint.

    Args:
        value: Integer scalar or integer-dtype NumPy array.
        bits: Positive signed storage width in bits; array inputs require
            ``bits <= 64``.

    Returns:
        The saturated integer scalar, or an ``int64`` array when ``value`` is
        an array.

    Raises:
        TypeError: If an array input does not have an integer dtype.
        ValueError: If ``bits`` is not positive.
        OverflowError: If an array input requires bounds outside ``int64``.
    """
    minimum, maximum = _signed_bounds(bits)
    if isinstance(value, np.ndarray):
        if bits > _INT64_BITS:
            raise OverflowError(
                f"Array saturation width must be <= {_INT64_BITS} bits; got {bits}."
            )
        return _clamp_array(value, minimum, maximum)
    return _clamp_scalar(value, minimum, maximum)


@overload
def saturate_int32(value: int) -> int: ...


@overload
def saturate_int32(value: np.ndarray) -> np.ndarray: ...


def saturate_int32(value: int | np.ndarray) -> int | np.ndarray:
    """Saturate an integer scalar or array to signed ``int32`` storage bounds.

    Args:
        value: Integer scalar or integer-dtype NumPy array.

    Returns:
        The saturated integer scalar, or an ``int64`` array when ``value`` is
        an array.

    Raises:
        TypeError: If an array input does not have an integer dtype.
    """
    if isinstance(value, np.ndarray):
        return _clamp_array(value, INT32_MIN, INT32_MAX)
    return _clamp_scalar(value, INT32_MIN, INT32_MAX)


@overload
def quantize_q(value: int, fractional_bits: int, *, bits: int = 32) -> int: ...


@overload
def quantize_q(value: np.ndarray, fractional_bits: int, *, bits: int = 32) -> np.ndarray: ...


def quantize_q(
    value: int | np.ndarray,
    fractional_bits: int,
    *,
    bits: int = 32,
) -> int | np.ndarray:
    """Quantize an integer value into signed Q-format fixed point.

    The stored value is ``value << fractional_bits`` saturated to the signed
    ``bits``-bit range (default ``int32``). Because the input is an integer
    value in whole units, scaling is an exact left shift with no rounding;
    saturation is the only lossy step.

    Args:
        value: Integer scalar or integer-dtype NumPy array of whole units.
        fractional_bits: Number of binary fractional bits; requires
            ``0 <= fractional_bits < bits``.
        bits: Signed storage width in bits; array inputs require ``bits <= 64``.

    Returns:
        The quantized signed fixed-point integer scalar, or an ``int64`` array
        when ``value`` is an array.

    Raises:
        TypeError: If an array input does not have an integer dtype.
        ValueError: If ``bits`` is not positive or ``fractional_bits`` is
            outside ``[0, bits)``.
        OverflowError: If an array shift/value exceeds signed ``int64``.
    """
    _validate_q_format(fractional_bits, bits)
    if isinstance(value, np.ndarray):
        if bits > _INT64_BITS or fractional_bits > _MAX_ARRAY_SHIFT:
            raise OverflowError(
                "Array Q-format quantization must fit in signed int64; "
                f"got bits={bits}, fractional_bits={fractional_bits}."
            )
        return _quantize_q_array(value, fractional_bits, bits)
    return _quantize_q_scalar(value, fractional_bits, bits)


def quantize_rational_q(
    numerator: int,
    denominator: int,
    fractional_bits: int,
    *,
    bits: int = 32,
) -> int:
    """Quantize a rational value into signed Q-format fixed point.

    Computes ``round_half_away(numerator * (1 << fractional_bits) /
    denominator)`` using exact integer arithmetic, then saturates to the signed
    ``bits``-bit range. This is the deterministic no-float bridge for training
    code that holds rational values.

    Args:
        numerator: Signed integer numerator of the real value.
        denominator: Positive integer denominator of the real value.
        fractional_bits: Number of binary fractional bits; requires
            ``0 <= fractional_bits < bits``.
        bits: Signed storage width in bits; defaults to ``32`` (``int32``).

    Returns:
        The saturated signed fixed-point integer.

    Raises:
        ValueError: If ``bits`` is not positive, ``fractional_bits`` is outside
            ``[0, bits)`` or ``denominator`` is not positive.
    """
    _validate_q_format(fractional_bits, bits)
    if denominator <= 0:
        raise ValueError(f"Denominator must be positive; got {denominator}.")
    scaled = numerator << fractional_bits
    quantized = round_div(scaled, denominator)
    minimum, maximum = _signed_bounds(bits)
    return _clamp_scalar(quantized, minimum, maximum)


@overload
def dequantize_q(value: int, fractional_bits: int) -> int: ...


@overload
def dequantize_q(value: np.ndarray, fractional_bits: int) -> np.ndarray: ...


def dequantize_q(value: int | np.ndarray, fractional_bits: int) -> int | np.ndarray:
    """Dequantize a signed Q-format value to a rounded integer.

    Applies :func:`round_rshift` with ``shift = fractional_bits``, so exact
    half ties round away from zero.

    Args:
        value: Signed fixed-point integer scalar or integer-dtype NumPy array.
        fractional_bits: Number of binary fractional bits; must be non-negative.

    Returns:
        The rounded integer scalar, or an ``int64`` array when ``value`` is an
        array.

    Raises:
        TypeError: If an array input does not have an integer dtype.
        ValueError: If ``fractional_bits`` is negative.
        OverflowError: If an array input uses ``fractional_bits >= 63`` or
            intermediate values leave signed ``int64``.
    """
    _validate_shift(fractional_bits)
    if isinstance(value, np.ndarray):
        return _round_rshift_array(value, fractional_bits)
    return _round_rshift_scalar(value, fractional_bits)


def dot_product_int64(
    left: Sequence[int] | np.ndarray,
    right: Sequence[int] | np.ndarray,
) -> int:
    """Accumulate a 1-D integer dot product into a signed ``int64`` result.

    Products and the accumulated total are computed exactly with Python
    integers and then checked against the signed ``int64`` range, so no
    intermediate overflow can occur. Callers requiring a different width must
    keep operands or transform the result explicitly.

    Args:
        left: First 1-D integer vector.
        right: Second 1-D integer vector of equal length.

    Returns:
        The exact dot product as a Python ``int`` within signed ``int64``.

    Raises:
        TypeError: If a NumPy vector does not have an integer dtype.
        ValueError: If either input is not 1-D or lengths differ.
        OverflowError: If the accumulated total leaves signed ``int64``.
    """
    left_values = _as_int_vector(left, "left")
    right_values = _as_int_vector(right, "right")
    if len(left_values) != len(right_values):
        raise ValueError(
            f"Dot-product vector lengths must match; got {len(left_values)} and "
            f"{len(right_values)}."
        )
    total = 0
    for left_value, right_value in zip(left_values, right_values, strict=True):
        total += int(left_value) * int(right_value)
    if total < INT64_MIN or total > INT64_MAX:
        raise OverflowError(f"Dot product {total} is outside signed int64 range.")
    return total


def dot_product_int64_batch(
    left: np.ndarray,
    right: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Accumulate batched dot products along the last axis in ``int64``.

    The final axis of ``left`` is contracted with 1-D ``right`` and every other
    axis is preserved. Arithmetic uses explicit signed ``int64`` accumulation.
    The result is exact when every product and partial sum fits signed
    ``int64``; callers must enforce that overflow precondition, matching the
    documented fixed-point operand bounds of the predictor ADRs.

    Args:
        left: Integer array with at least two dimensions ``(..., features)``.
        right: 1-D integer vector of length ``left.shape[-1]``.

    Returns:
        An ``int64`` array with shape ``left.shape[:-1]``.

    Raises:
        TypeError: If ``left`` does not have an integer dtype.
        ValueError: If ``left`` has fewer than two dimensions, ``right`` is not
            1-D or its length does not match ``left.shape[-1]``.
    """
    _require_integer_array(left, "left")
    if left.ndim < _BATCH_MIN_DIMENSIONS:
        raise ValueError(
            "Batched dot-product left input must have at least "
            f"{_BATCH_MIN_DIMENSIONS} dimensions; got {left.ndim}."
        )
    right_values = _as_int_vector(right, "right")
    right_array = np.asarray(right_values, dtype=np.int64)
    if left.shape[-1] != right_array.shape[0]:
        raise ValueError(
            f"Batched dot-product feature dimensions must match; got {left.shape[-1]} and "
            f"{right_array.shape[0]}."
        )
    products = np.asarray(left, dtype=np.int64) * right_array
    result = np.sum(products, axis=-1, dtype=np.int64)
    return np.asarray(result, dtype=np.int64)


@overload
def finalize_prediction(
    prediction: int,
    *,
    bit_depth: int = 8,
    shift: int = 0,
) -> int: ...


@overload
def finalize_prediction(
    prediction: np.ndarray,
    *,
    bit_depth: int = 8,
    shift: int = 0,
) -> np.ndarray: ...


def finalize_prediction(
    prediction: int | np.ndarray,
    *,
    bit_depth: int = 8,
    shift: int = 0,
) -> int | np.ndarray:
    """Finalize a prediction with the shared C-ADR-0004 clamp rule.

    Implements ``clamp(round_integer(prediction), 0, (1 << bit_depth) - 1)``,
    where ``round_integer`` is :func:`round_rshift` with ``shift``. Use
    ``shift = 0`` for an already-integral prediction and the fixed-point
    fractional width for quantized corrections.

    Args:
        prediction: Candidate integer prediction scalar or integer NumPy array.
        bit_depth: Positive declared image bit depth.
        shift: Non-negative fixed-point fractional bits to round away.

    Returns:
        The clamped integer prediction scalar, or an ``int64`` array when
        ``prediction`` is an array.

    Raises:
        TypeError: If an array input does not have an integer dtype.
        ValueError: If ``bit_depth`` is not positive or ``shift`` is negative.
        OverflowError: If an array input's rounded bounds or intermediates do
            not fit in signed ``int64``.
    """
    if bit_depth <= 0:
        raise ValueError(f"Bit depth must be positive; got {bit_depth}.")
    _validate_shift(shift)
    maximum = (1 << bit_depth) - 1
    if isinstance(prediction, np.ndarray):
        rounded = _round_rshift_array(prediction, shift)
        return _clamp_array(rounded, 0, maximum)
    rounded_value = _round_rshift_scalar(prediction, shift)
    return _clamp_scalar(rounded_value, 0, maximum)


@overload
def residual(actual: int, predicted: int) -> int: ...


@overload
def residual(actual: np.ndarray, predicted: int | np.ndarray) -> np.ndarray: ...


@overload
def residual(actual: int, predicted: np.ndarray) -> np.ndarray: ...


def residual(
    actual: int | np.ndarray,
    predicted: int | np.ndarray,
) -> int | np.ndarray:
    """Return the shared signed residual ``actual - predicted``.

    Args:
        actual: Reconstructed or source sample value scalar or NumPy array.
        predicted: Finalized clamped prediction scalar or NumPy array.

    Returns:
        The signed integer residual scalar, or an ``int64`` array when either
        input is an array.

    Raises:
        TypeError: If an array input does not have an integer dtype.
    """
    if isinstance(actual, np.ndarray) or isinstance(predicted, np.ndarray):
        difference = _integer_array(actual, "actual") - _integer_array(predicted, "predicted")
        return np.asarray(difference, dtype=np.int64)
    return actual - predicted


def _validate_shift(shift: int) -> None:
    if shift < 0:
        raise ValueError(f"Shift must be non-negative; got {shift}.")


def _validate_q_format(fractional_bits: int, bits: int) -> None:
    if bits <= 0:
        raise ValueError(f"Signed storage width must be positive; got {bits}.")
    if fractional_bits < 0 or fractional_bits >= bits:
        raise ValueError(
            "Fractional bits must satisfy 0 <= fractional_bits < bits; "
            f"got fractional_bits={fractional_bits}, bits={bits}."
        )


def _signed_bounds(bits: int) -> tuple[int, int]:
    if bits <= 0:
        raise ValueError(f"Signed storage width must be positive; got {bits}.")
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def _require_integer_array(value: np.ndarray, name: str) -> None:
    if not np.issubdtype(value.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype; got {value.dtype}.")


def _integer_array(value: int | np.ndarray, name: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        _require_integer_array(value, name)
    return np.asarray(value, dtype=np.int64)


def _as_int_vector(values: Sequence[int] | np.ndarray, name: str) -> Sequence[int]:
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1-D; got {values.ndim} dimensions.")
        _require_integer_array(values, name)
        return [int(value) for value in values]
    return values


def _clamp_scalar(value: int, lower: int, upper: int) -> int:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


def _clamp_array(value: np.ndarray, lower: int, upper: int) -> np.ndarray:
    _require_integer_array(value, "value")
    if lower < INT64_MIN or upper > INT64_MAX:
        raise OverflowError(f"Array clamp bounds [{lower}, {upper}] do not fit in signed int64.")
    clipped = np.clip(np.asarray(value, dtype=np.int64), np.int64(lower), np.int64(upper))
    return np.asarray(clipped, dtype=np.int64)


def _round_rshift_scalar(value: int, shift: int) -> int:
    if shift == 0:
        return value
    offset = 1 << (shift - 1)
    if value >= 0:
        return (value + offset) >> shift
    return -(((-value) + offset) >> shift)


def _round_rshift_array(value: np.ndarray, shift: int) -> np.ndarray:
    _require_integer_array(value, "value")
    data = np.asarray(value, dtype=np.int64)
    if shift == 0:
        return data.copy()
    if shift > _MAX_ARRAY_SHIFT:
        raise OverflowError(
            f"Array right-shift must be at most {_MAX_ARRAY_SHIFT} bits to fit in signed "
            f"int64; got {shift}."
        )
    offset = np.int64(1) << np.int64(shift - 1)
    shift_value = np.int64(shift)
    positive = (data + offset) >> shift_value
    negative = -(((-data) + offset) >> shift_value)
    return np.asarray(np.where(data >= 0, positive, negative), dtype=np.int64)


def _quantize_q_scalar(value: int, fractional_bits: int, bits: int) -> int:
    shifted = value << fractional_bits
    minimum, maximum = _signed_bounds(bits)
    return _clamp_scalar(shifted, minimum, maximum)


def _quantize_q_array(value: np.ndarray, fractional_bits: int, bits: int) -> np.ndarray:
    _require_integer_array(value, "value")
    data = np.asarray(value, dtype=np.int64)
    shifted = np.left_shift(data, np.int64(fractional_bits))
    minimum, maximum = _signed_bounds(bits)
    return _clamp_array(shifted, minimum, maximum)
