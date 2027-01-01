"""Deterministic integer and fixed-point primitives for deployed inference.

Implements the integer-only path of C-ADR-0004 for predictors injected under
C-ADR-0001 and the selected ML predictors (P-ADR-0001, P-ADR-0006); encoder
batch and decoder sequential paths call these helpers for bit-identical results.
No floating-point arithmetic is permitted. Array paths compute in signed
``int64`` and reject non-integer dtypes (``TypeError``), invalid shifts/bounds
(``ValueError``) and values or bounds outside ``int64`` (``OverflowError``).
Scalar Python ``int`` paths are exact unless a width or saturation is requested.
"""

from collections.abc import Sequence
from typing import Final, cast, overload

import numpy as np

INT32_MIN: Final = -(1 << 31)
INT32_MAX: Final = (1 << 31) - 1
INT64_MIN: Final = -(1 << 63)
INT64_MAX: Final = (1 << 63) - 1

_INT64_BITS: Final = 64
_MAX_ARRAY_SHIFT: Final = 62
_BATCH_MIN_DIMENSIONS: Final = 2


def clamp_integer[T: int | np.ndarray](
    value: T,
    lower: int,
    upper: int,
) -> T:
    """Clamp an integer scalar or integer NumPy array to ``[lower, upper]``.

    Returns an ``int64`` array when ``value`` is an array.

    Raises:
        ValueError: If ``lower > upper``.
        OverflowError: If array bounds do not fit in signed ``int64``.
    """
    if lower > upper:
        raise ValueError(f"Invalid clamp bounds: lower {lower} exceeds upper {upper}.")
    if isinstance(value, np.ndarray):
        return cast(T, _clamp_array(value, lower, upper))
    return cast(T, _clamp_scalar(value, lower, upper))


def round_rshift[T: int | np.ndarray](value: T, shift: int) -> T:
    """Round a right-shift by ``shift`` bits half away from zero.

    This is the canonical round-half-away-from-zero tie rule of C-ADR-0004;
    exact half ties round away from zero and ``shift == 0`` returns ``value``
    unchanged. Use :func:`round_div` for general integer division with the same
    tie rule.

    Raises:
        ValueError: If ``shift`` is negative.
        OverflowError: If an array input uses ``shift >= 63`` or intermediate
            values leave signed ``int64``.
    """
    _validate_shift(shift)
    if isinstance(value, np.ndarray):
        return cast(T, _round_rshift_array(value, shift))
    return cast(T, _round_rshift_scalar(value, shift))


def quantize_rational_q(
    numerator: int,
    denominator: int,
    fractional_bits: int,
    *,
    bits: int = 32,
) -> int:
    """Quantize a rational value into signed Q-format fixed point.

    Computes the rounded-scaled ratio with exact integer arithmetic, then
    saturates to the signed ``bits``-bit range (C-ADR-0004).

    Raises:
        ValueError: If ``bits``/``fractional_bits`` is invalid or ``denominator``
            is not positive.
    """
    _validate_q_format(fractional_bits, bits)
    if denominator <= 0:
        raise ValueError(f"Denominator must be positive; got {denominator}.")
    # Left shift scales the ratio by 2**fractional_bits into Q-format.
    scaled = numerator << fractional_bits
    quantized = round_div(scaled, denominator)
    minimum, maximum = _signed_bounds(bits)
    return _clamp_scalar(quantized, minimum, maximum)


def round_div(numerator: int, denominator: int) -> int:
    """Divide integers, rounding exact half ties away from zero.

    Uses the tie rule of :func:`round_rshift` (C-ADR-0004); for ``denominator ==
    1 << shift`` the result equals ``round_rshift(numerator, shift)``.

    Raises:
        ValueError: If ``denominator`` is not positive.
    """
    if denominator <= 0:
        raise ValueError(f"Denominator must be positive; got {denominator}.")
    magnitude = -numerator if numerator < 0 else numerator
    # Adding denominator before dividing by 2*denominator rounds half ties away from zero.
    rounded = (2 * magnitude + denominator) // (2 * denominator)
    return -rounded if numerator < 0 else rounded


def saturate_signed[T: int | np.ndarray](value: T, bits: int) -> T:
    """Saturate an integer scalar or array to a signed ``bits``-bit range.

    Returns an ``int64`` array when ``value`` is an array; array inputs require
    ``bits <= 64``.

    Raises:
        ValueError: If ``bits`` is not positive.
        OverflowError: If array bounds do not fit in signed ``int64``.
    """
    minimum, maximum = _signed_bounds(bits)
    if isinstance(value, np.ndarray):
        if bits > _INT64_BITS:
            raise OverflowError(
                f"Array saturation width must be <= {_INT64_BITS} bits; got {bits}."
            )
        return cast(T, _clamp_array(value, minimum, maximum))
    return cast(T, _clamp_scalar(value, minimum, maximum))


def saturate_int32[T: int | np.ndarray](value: T) -> T:
    """Saturate an integer scalar or array to signed ``int32`` storage bounds."""
    if isinstance(value, np.ndarray):
        return cast(T, _clamp_array(value, INT32_MIN, INT32_MAX))
    return cast(T, _clamp_scalar(value, INT32_MIN, INT32_MAX))


def quantize_q[T: int | np.ndarray](
    value: T,
    fractional_bits: int,
    *,
    bits: int = 32,
) -> T:
    """Quantize whole-unit integer values into signed Q-format fixed point.

    A Q-format value stores the real number ``stored / 2**fractional_bits``.
    Scaling by ``fractional_bits`` is an exact left shift that multiplies by
    ``2**fractional_bits``; saturation to ``bits`` (default 32) is the only
    lossy step. Requires ``0 <= fractional_bits < bits``; array inputs also
    require ``bits <= 64`` and ``fractional_bits <= 62``.
    """
    _validate_q_format(fractional_bits, bits)
    if isinstance(value, np.ndarray):
        if bits > _INT64_BITS or fractional_bits > _MAX_ARRAY_SHIFT:
            raise OverflowError(
                "Array Q-format quantization must fit in signed int64; "
                f"got bits={bits}, fractional_bits={fractional_bits}."
            )
        return cast(T, _quantize_q_array(value, fractional_bits, bits))
    return cast(T, _quantize_q_scalar(value, fractional_bits, bits))


def dequantize_q[T: int | np.ndarray](value: T, fractional_bits: int) -> T:
    """Dequantize a signed Q-format value via :func:`round_rshift`."""
    _validate_shift(fractional_bits)
    if isinstance(value, np.ndarray):
        return cast(T, _round_rshift_array(value, fractional_bits))
    return cast(T, _round_rshift_scalar(value, fractional_bits))


def dot_product_int64(
    left: Sequence[int] | np.ndarray,
    right: Sequence[int] | np.ndarray,
) -> int:
    """Accumulate a 1-D integer dot product exactly into a signed ``int64`` int.

    Products and sums use Python integers, so no intermediate overflow occurs.

    Raises:
        ValueError: If either input is not 1-D or lengths differ.
        OverflowError: If the final total leaves signed ``int64``.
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

    The final axis of ``left`` contracts with 1-D ``right``; other axes are
    preserved. Callers must enforce that every product and partial sum fits
    signed ``int64``; this helper does not check overflow.

    Raises:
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
    # Caller-enforced precondition: every product and partial sum fits signed int64.
    products = np.asarray(left, dtype=np.int64) * right_array
    result = np.sum(products, axis=-1, dtype=np.int64)
    return np.asarray(result, dtype=np.int64)


def finalize_prediction[T: int | np.ndarray](
    prediction: T,
    *,
    bit_depth: int = 8,
    shift: int = 0,
) -> T:
    """Finalize a prediction with the shared C-ADR-0004 clamp rule.

    Applies :func:`round_rshift` with ``shift`` then clamps to
    ``[0, (1 << bit_depth) - 1]``; ``shift = 0`` for integral predictions.

    Raises:
        ValueError: If ``bit_depth`` is not positive or ``shift`` is negative.
        OverflowError: If array rounding leaves signed ``int64``.
    """
    if bit_depth <= 0:
        raise ValueError(f"Bit depth must be positive; got {bit_depth}.")
    _validate_shift(shift)
    # Largest value representable by an unsigned bit_depth sample.
    maximum = (1 << bit_depth) - 1
    if isinstance(prediction, np.ndarray):
        rounded = _round_rshift_array(prediction, shift)
        return cast(T, _clamp_array(rounded, 0, maximum))
    rounded_value = _round_rshift_scalar(prediction, shift)
    return cast(T, _clamp_scalar(rounded_value, 0, maximum))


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
    """Return the shared signed residual ``actual - predicted``."""
    if isinstance(actual, np.ndarray) or isinstance(predicted, np.ndarray):
        difference = _integer_array(actual, "actual") - _integer_array(predicted, "predicted")
        return np.asarray(difference, dtype=np.int64)
    return actual - predicted


def _quantize_q_array(value: np.ndarray, fractional_bits: int, bits: int) -> np.ndarray:
    _require_integer_array(value, "value")
    data = np.asarray(value, dtype=np.int64)
    # Left shift scales by 2**fractional_bits into Q-format before saturation.
    shifted = np.left_shift(data, np.int64(fractional_bits))
    minimum, maximum = _signed_bounds(bits)
    return _clamp_array(shifted, minimum, maximum)


def _quantize_q_scalar(value: int, fractional_bits: int, bits: int) -> int:
    # Exact scaling into Q-format; saturation is the only lossy step.
    shifted = value << fractional_bits
    minimum, maximum = _signed_bounds(bits)
    return _clamp_scalar(shifted, minimum, maximum)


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


def _clamp_array(value: np.ndarray, lower: int, upper: int) -> np.ndarray:
    _require_integer_array(value, "value")
    if lower < INT64_MIN or upper > INT64_MAX:
        raise OverflowError(f"Array clamp bounds [{lower}, {upper}] do not fit in signed int64.")
    clipped = np.clip(np.asarray(value, dtype=np.int64), np.int64(lower), np.int64(upper))
    return np.asarray(clipped, dtype=np.int64)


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
    # Adding half of 2**shift before the floor shift rounds half ties away from zero;
    # apply the sign explicitly because right-shifting negative values floors.
    offset = np.int64(1) << np.int64(shift - 1)
    shift_value = np.int64(shift)
    positive = (data + offset) >> shift_value
    negative = -(((-data) + offset) >> shift_value)
    return np.asarray(np.where(data >= 0, positive, negative), dtype=np.int64)


def _round_rshift_scalar(value: int, shift: int) -> int:
    if shift == 0:
        return value
    # Same half-away-from-zero rule as the array path; right shift divides by 2**shift.
    offset = 1 << (shift - 1)
    if value >= 0:
        return (value + offset) >> shift
    return -(((-value) + offset) >> shift)


def _clamp_scalar(value: int, lower: int, upper: int) -> int:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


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
    # Two's-complement signed range for a bits-wide integer.
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def _require_integer_array(value: np.ndarray, name: str) -> None:
    if not np.issubdtype(value.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype; got {value.dtype}.")
