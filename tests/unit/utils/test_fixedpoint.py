from typing import assert_type

import numpy as np
import pytest

from jpg_compress.utils.fixedpoint import (
    INT32_MAX,
    INT32_MIN,
    INT64_MAX,
    INT64_MIN,
    clamp_integer,
    dequantize_q,
    dot_product_int64,
    dot_product_int64_batch,
    finalize_prediction,
    quantize_q,
    quantize_rational_q,
    residual,
    round_div,
    round_rshift,
    saturate_int32,
    saturate_signed,
)
from tests.factories import DEFAULT_SEED, build_residual_stream


def test_fixedpoint_generics_preserve_scalar_array_union_and_residual_overload_types_passes() -> (
    None
):
    scalar = 7
    array: np.ndarray = np.array([-2, 0, 7], dtype=np.int64)
    union: int | np.ndarray = scalar

    assert_type(clamp_integer(scalar, 0, 255), int)
    assert_type(clamp_integer(array, 0, 255), np.ndarray)
    assert_type(clamp_integer(union, 0, 255), int | np.ndarray)

    assert_type(round_rshift(scalar, 1), int)
    assert_type(round_rshift(array, 1), np.ndarray)
    assert_type(round_rshift(union, 1), int | np.ndarray)

    assert_type(saturate_signed(scalar, 8), int)
    assert_type(saturate_signed(array, 8), np.ndarray)
    assert_type(saturate_signed(union, 8), int | np.ndarray)

    assert_type(saturate_int32(scalar), int)
    assert_type(saturate_int32(array), np.ndarray)
    assert_type(saturate_int32(union), int | np.ndarray)

    assert_type(quantize_q(scalar, 4), int)
    assert_type(quantize_q(array, 4), np.ndarray)
    assert_type(quantize_q(union, 4), int | np.ndarray)

    assert_type(dequantize_q(scalar, 1), int)
    assert_type(dequantize_q(array, 1), np.ndarray)
    assert_type(dequantize_q(union, 1), int | np.ndarray)

    assert_type(finalize_prediction(scalar), int)
    assert_type(finalize_prediction(array), np.ndarray)
    assert_type(finalize_prediction(union), int | np.ndarray)

    assert_type(residual(scalar, scalar), int)
    assert_type(residual(array, array), np.ndarray)
    assert_type(residual(array, scalar), np.ndarray)
    assert_type(residual(scalar, array), np.ndarray)


@pytest.mark.parametrize(
    ("value", "shift", "expected"),
    [
        (0, 0, 0),
        (0, 3, 0),
        (7, 0, 7),
        (-7, 0, -7),
        (4, 2, 1),
        (5, 1, 3),
        (7, 2, 2),
        (1, 2, 0),
        (-4, 2, -1),
        (-5, 1, -3),
        (-7, 2, -2),
        (-1, 2, 0),
        (1, 1, 1),
        (3, 1, 2),
        (-1, 1, -1),
        (-3, 1, -2),
        (2, 2, 1),
        (6, 2, 2),
        (-2, 2, -1),
        (-6, 2, -2),
    ],
    ids=[
        "zero-shift-zero",
        "zero",
        "positive-identity",
        "negative-identity",
        "positive-exact",
        "positive-tie-shift-1",
        "positive-non-tie",
        "positive-rounds-to-zero",
        "negative-exact",
        "negative-tie-shift-1",
        "negative-non-tie",
        "negative-rounds-to-zero",
        "positive-half-tie",
        "positive-odd-tie",
        "negative-half-tie",
        "negative-odd-tie",
        "positive-quarter-tie",
        "positive-quarter-odd-tie",
        "negative-quarter-tie",
        "negative-quarter-odd-tie",
    ],
)
def test_round_rshift_scalar_passes(value: int, shift: int, expected: int) -> None:
    result = round_rshift(value, shift)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_round_rshift_array_matches_scalar_passes() -> None:
    values = build_residual_stream(shape=(64,), seed=DEFAULT_SEED)

    for shift in (0, 1, 2, 3, 5):
        rounded = round_rshift(values, shift)
        expected = np.array(
            [round_rshift(int(value), shift) for value in values],
            dtype=np.int64,
        )

        assert rounded.dtype == np.int64
        assert rounded.shape == values.shape
        np.testing.assert_array_equal(rounded, expected)


def test_round_rshift_array_ties_and_edge_values_passes() -> None:
    values = np.array([-6, -3, -2, -1, 0, 1, 2, 3, 6], dtype=np.int64)
    before = values.copy()

    rounded = round_rshift(values, 2)

    np.testing.assert_array_equal(
        rounded,
        np.array([-2, -1, -1, 0, 0, 0, 1, 1, 2], dtype=np.int64),
    )
    assert rounded.dtype == np.int64
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize("shift", [-1, -5], ids=["negative", "far-negative"])
def test_round_rshift_fails_for_negative_shift(shift: int) -> None:
    with pytest.raises(ValueError, match="Shift must be non-negative"):
        round_rshift(5, shift)


def test_round_rshift_array_fails_for_float_dtype() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="value must have an integer dtype"):
        round_rshift(values, 1)


def test_round_rshift_array_fails_for_shift_above_int64_limit() -> None:
    values = np.array([1, 2], dtype=np.int64)

    with pytest.raises(OverflowError, match="at most 62 bits"):
        round_rshift(values, 63)


@pytest.mark.parametrize(
    ("numerator", "denominator", "expected"),
    [
        (0, 5, 0),
        (7, 1, 7),
        (-7, 1, -7),
        (7, 3, 2),
        (8, 3, 3),
        (-7, 3, -2),
        (-8, 3, -3),
        (1, 2, 1),
        (-1, 2, -1),
        (3, 2, 2),
        (-3, 2, -2),
        (1, 4, 0),
        (3, 4, 1),
        (-3, 4, -1),
        (5, 4, 1),
        (-5, 4, -1),
    ],
    ids=[
        "zero",
        "positive-whole",
        "negative-whole",
        "positive-non-tie-low",
        "positive-non-tie-high",
        "negative-non-tie-low",
        "negative-non-tie-high",
        "positive-half-tie",
        "negative-half-tie",
        "positive-odd-half-tie",
        "negative-odd-half-tie",
        "positive-quarter-low",
        "positive-quarter-high",
        "negative-quarter-high",
        "negative-quarter-odd-high",
        "negative-quarter-odd-low",
    ],
)
def test_round_div_passes(numerator: int, denominator: int, expected: int) -> None:
    result = round_div(numerator, denominator)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_round_div_by_power_of_two_matches_rshift_passes() -> None:
    values = build_residual_stream(shape=(64,), seed=DEFAULT_SEED)
    samples = [int(value) for value in values]

    for shift in range(7):
        denominator = 1 << shift
        for value in samples:
            assert round_div(value, denominator) == round_rshift(value, shift)


@pytest.mark.parametrize(
    "denominator", [0, -1, -16], ids=["zero", "negative-one", "negative-power"]
)
def test_round_div_fails_for_nonpositive_denominator(denominator: int) -> None:
    with pytest.raises(ValueError, match="Denominator must be positive"):
        round_div(5, denominator)


@pytest.mark.parametrize(
    ("value", "lower", "upper", "expected"),
    [
        (-5, 0, 255, 0),
        (0, 0, 255, 0),
        (128, 0, 255, 128),
        (255, 0, 255, 255),
        (300, 0, 255, 255),
        (-300, -255, 255, -255),
    ],
    ids=["below", "lower-boundary", "interior", "upper-boundary", "above", "symmetric-below"],
)
def test_clamp_integer_scalar_passes(
    value: int,
    lower: int,
    upper: int,
    expected: int,
) -> None:
    result = clamp_integer(value, lower, upper)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_clamp_integer_array_passes() -> None:
    values = np.array([-300, -1, 0, 128, 255, 256], dtype=np.int64)
    before = values.copy()

    clamped = clamp_integer(values, 0, 255)

    np.testing.assert_array_equal(
        clamped,
        np.array([0, 0, 0, 128, 255, 255], dtype=np.int64),
    )
    assert clamped.dtype == np.int64
    np.testing.assert_array_equal(values, before)


def test_clamp_integer_scalar_supports_wide_python_bounds() -> None:
    lower = -(1 << 100)
    upper = 1 << 100

    assert clamp_integer(0, lower, upper) == 0
    assert clamp_integer(-(1 << 200), lower, upper) == lower
    assert clamp_integer(1 << 200, lower, upper) == upper


def test_clamp_integer_fails_for_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="lower 10 exceeds upper 5"):
        clamp_integer(7, 10, 5)


def test_clamp_integer_array_fails_for_float_dtype() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="value must have an integer dtype"):
        clamp_integer(values, 0, 255)


def test_clamp_integer_array_fails_for_bounds_outside_int64() -> None:
    values = np.array([0, 1], dtype=np.int64)

    with pytest.raises(OverflowError, match="do not fit in signed int64"):
        clamp_integer(values, -(1 << 70), 1 << 70)


@pytest.mark.parametrize(
    ("value", "bits", "expected"),
    [
        (-200, 8, -128),
        (-128, 8, -128),
        (-1, 8, -1),
        (0, 8, 0),
        (127, 8, 127),
        (128, 8, 127),
        (200, 8, 127),
        (-1, 1, -1),
        (0, 1, 0),
        (1, 1, 0),
        (INT32_MIN - 1, 32, INT32_MIN),
        (INT32_MIN, 32, INT32_MIN),
        (0, 32, 0),
        (INT32_MAX, 32, INT32_MAX),
        (INT32_MAX + 1, 32, INT32_MAX),
        (INT64_MIN, 64, INT64_MIN),
        (INT64_MAX, 64, INT64_MAX),
    ],
    ids=[
        "below-int8",
        "int8-min",
        "int8-negative",
        "int8-zero",
        "int8-max",
        "above-int8",
        "far-above-int8",
        "int1-min",
        "int1-zero",
        "above-int1",
        "below-int32",
        "int32-min",
        "int32-zero",
        "int32-max",
        "above-int32",
        "int64-min",
        "int64-max",
    ],
)
def test_saturate_signed_scalar_passes(value: int, bits: int, expected: int) -> None:
    result = saturate_signed(value, bits)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_saturate_signed_array_passes() -> None:
    values = np.array([-40000, -32768, 0, 32767, 40000], dtype=np.int64)
    before = values.copy()

    saturated = saturate_signed(values, 16)

    np.testing.assert_array_equal(
        saturated,
        np.array([-32768, -32768, 0, 32767, 32767], dtype=np.int64),
    )
    assert saturated.dtype == np.int64
    np.testing.assert_array_equal(values, before)


def test_saturate_int32_exposes_exact_storage_bounds_passes() -> None:
    assert (INT32_MIN, INT32_MAX) == (-(1 << 31), (1 << 31) - 1)
    assert saturate_int32(INT32_MIN - 5) == INT32_MIN
    assert saturate_int32(INT32_MAX + 5) == INT32_MAX
    values = np.array([INT32_MIN - 1, 0, INT32_MAX + 1], dtype=np.int64)
    np.testing.assert_array_equal(
        saturate_int32(values),
        np.array([INT32_MIN, 0, INT32_MAX], dtype=np.int64),
    )


@pytest.mark.parametrize("bits", [0, -1], ids=["zero", "negative"])
def test_saturate_signed_fails_for_nonpositive_bits(bits: int) -> None:
    with pytest.raises(ValueError, match="Signed storage width must be positive"):
        saturate_signed(1, bits)


def test_saturate_signed_array_fails_for_width_above_int64() -> None:
    values = np.array([0, 1], dtype=np.int64)

    with pytest.raises(OverflowError, match="must be <= 64 bits"):
        saturate_signed(values, 65)


def test_saturate_signed_array_fails_for_float_dtype() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="value must have an integer dtype"):
        saturate_signed(values, 16)


def test_saturate_int32_array_fails_for_float_dtype() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="value must have an integer dtype"):
        saturate_int32(values)


@pytest.mark.parametrize(
    ("value", "fractional_bits", "bits", "expected"),
    [
        (0, 16, 32, 0),
        (1, 0, 32, 1),
        (-1, 0, 32, -1),
        (1, 8, 32, 256),
        (-1, 8, 32, -256),
        (32767, 16, 32, 32767 << 16),
        (-32768, 16, 32, INT32_MIN),
        (32768, 16, 32, INT32_MAX),
        (-32769, 16, 32, INT32_MIN),
        (127, 0, 8, 127),
        (128, 0, 8, 127),
        (-128, 0, 8, -128),
        (-129, 0, 8, -128),
        (1 << 40, 4, 32, INT32_MAX),
        (-(1 << 40), 4, 32, INT32_MIN),
    ],
    ids=[
        "zero",
        "identity-positive",
        "identity-negative",
        "positive-one-q8",
        "negative-one-q8",
        "positive-max-q16",
        "negative-min-q16",
        "positive-saturates-q16",
        "negative-saturates-q16",
        "int8-max",
        "int8-saturates-high",
        "int8-min",
        "int8-saturates-low",
        "huge-positive-saturates",
        "huge-negative-saturates",
    ],
)
def test_quantize_q_scalar_passes(
    value: int,
    fractional_bits: int,
    bits: int,
    expected: int,
) -> None:
    result = quantize_q(value, fractional_bits, bits=bits)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_quantize_q_array_matches_scalar_and_saturates_passes() -> None:
    values = np.array([0, 1, -1, 32767, 32768, -32768, -32769], dtype=np.int64)
    before = values.copy()

    quantized = quantize_q(values, 16, bits=32)

    expected = np.array(
        [quantize_q(int(value), 16, bits=32) for value in values],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(
        quantized,
        np.array([0, 65536, -65536, 32767 << 16, INT32_MAX, INT32_MIN, INT32_MIN], dtype=np.int64),
    )
    np.testing.assert_array_equal(quantized, expected)
    assert quantized.dtype == np.int64
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize(
    ("fractional_bits", "bits"),
    [(-1, 32), (32, 32), (33, 32), (0, 0), (0, -8)],
    ids=[
        "negative-fractional-bits",
        "fractional-bits-equal-width",
        "fractional-bits-above-width",
        "zero-width",
        "negative-width",
    ],
)
def test_quantize_q_fails_for_invalid_q_format(fractional_bits: int, bits: int) -> None:
    with pytest.raises(ValueError, match=r"Fractional bits must satisfy|Signed storage width"):
        quantize_q(1, fractional_bits, bits=bits)


def test_quantize_q_array_fails_for_width_above_int64() -> None:
    values = np.array([0, 1], dtype=np.int64)

    with pytest.raises(OverflowError, match="must fit in signed int64"):
        quantize_q(values, 0, bits=65)


def test_quantize_q_array_fails_for_float_dtype() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="value must have an integer dtype"):
        quantize_q(values, 8)


@pytest.mark.parametrize(
    ("numerator", "denominator", "fractional_bits", "bits", "expected"),
    [
        (0, 3, 8, 32, 0),
        (1, 2, 8, 32, 128),
        (-1, 2, 8, 32, -128),
        (1, 3, 4, 32, 5),
        (-1, 3, 4, 32, -5),
        (2, 3, 4, 32, 11),
        (1, 4, 1, 32, 1),
        (-1, 4, 1, 32, -1),
        (1, 2, 0, 32, 1),
        (-1, 2, 0, 32, -1),
        (32767, 1, 16, 32, 32767 << 16),
        (32768, 1, 16, 32, INT32_MAX),
        (-32769, 1, 16, 32, INT32_MIN),
    ],
    ids=[
        "zero",
        "positive-half",
        "negative-half",
        "positive-third",
        "negative-third",
        "positive-two-thirds",
        "positive-quarter-tie-rounds-up",
        "negative-quarter-tie-rounds-down",
        "positive-half-zero-fraction-bits",
        "negative-half-zero-fraction-bits",
        "positive-max-q16",
        "positive-saturates-q16",
        "negative-saturates-q16",
    ],
)
def test_quantize_rational_q_passes(
    numerator: int,
    denominator: int,
    fractional_bits: int,
    bits: int,
    expected: int,
) -> None:
    result = quantize_rational_q(
        numerator,
        denominator,
        fractional_bits,
        bits=bits,
    )

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


@pytest.mark.parametrize("denominator", [0, -1], ids=["zero", "negative"])
def test_quantize_rational_q_fails_for_nonpositive_denominator(denominator: int) -> None:
    with pytest.raises(ValueError, match="Denominator must be positive"):
        quantize_rational_q(1, denominator, 8)


@pytest.mark.parametrize(
    ("fractional_bits", "bits"),
    [(-1, 32), (32, 32), (0, 0)],
    ids=["negative-fractional-bits", "fractional-bits-equal-width", "zero-width"],
)
def test_quantize_rational_q_fails_for_invalid_q_format(
    fractional_bits: int,
    bits: int,
) -> None:
    with pytest.raises(ValueError, match=r"Fractional bits must satisfy|Signed storage width"):
        quantize_rational_q(1, 2, fractional_bits, bits=bits)


@pytest.mark.parametrize(
    ("value", "fractional_bits", "expected"),
    [
        (0, 8, 0),
        (5, 0, 5),
        (-5, 0, -5),
        (127, 8, 0),
        (-127, 8, 0),
        (128, 8, 1),
        (-128, 8, -1),
        (256, 8, 1),
        (-256, 8, -1),
        (383, 8, 1),
        (-384, 8, -2),
        (384, 8, 2),
        (511, 8, 2),
    ],
    ids=[
        "zero",
        "identity-positive",
        "identity-negative",
        "below-half-positive",
        "above-negative-half",
        "positive-half-tie",
        "negative-half-tie",
        "positive-whole",
        "negative-whole",
        "positive-non-tie",
        "negative-tie",
        "positive-tie",
        "positive-above-tie",
    ],
)
def test_dequantize_q_scalar_passes(
    value: int,
    fractional_bits: int,
    expected: int,
) -> None:
    result = dequantize_q(value, fractional_bits)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_dequantize_q_array_matches_scalar_passes() -> None:
    values = np.array([-256, -128, -1, 0, 1, 128, 511], dtype=np.int64)
    before = values.copy()

    dequantized = dequantize_q(values, 8)

    expected = np.array(
        [dequantize_q(int(value), 8) for value in values],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(
        dequantized,
        np.array([-1, -1, 0, 0, 0, 1, 2], dtype=np.int64),
    )
    np.testing.assert_array_equal(dequantized, expected)
    assert dequantized.dtype == np.int64
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize("fractional_bits", [-1, -8], ids=["negative", "far-negative"])
def test_dequantize_q_fails_for_negative_fractional_bits(fractional_bits: int) -> None:
    with pytest.raises(ValueError, match="Shift must be non-negative"):
        dequantize_q(16, fractional_bits)


@pytest.mark.parametrize(
    ("prediction", "bit_depth", "shift", "expected"),
    [
        (0, 8, 0, 0),
        (128, 8, 0, 128),
        (255, 8, 0, 255),
        (256, 8, 0, 255),
        (300, 8, 0, 255),
        (-1, 8, 0, 0),
        (-300, 8, 0, 0),
        (65535, 16, 0, 65535),
        (65536, 16, 0, 65535),
        (-1, 16, 0, 0),
        (1, 8, 1, 1),
        (3, 8, 1, 2),
        (511, 8, 1, 255),
        (509, 8, 1, 255),
        (-1, 8, 1, 0),
        (-3, 8, 1, 0),
        (1, 8, 2, 0),
        (2, 8, 2, 1),
        (3, 8, 2, 1),
        (-2, 8, 2, 0),
        (383, 8, 1, 192),
    ],
    ids=[
        "zero",
        "interior",
        "upper-boundary",
        "above-upper",
        "far-above-upper",
        "below-lower",
        "far-below-lower",
        "bit-depth-16-max",
        "bit-depth-16-above",
        "bit-depth-16-negative",
        "rounded-positive",
        "rounded-positive-tie",
        "rounded-saturates-high",
        "rounded-near-max",
        "rounded-negative-clamps",
        "rounded-negative-tie-clamps",
        "quarter-rounds-to-zero",
        "half-tie-rounds-up",
        "three-quarter-rounds-up",
        "negative-half-rounds-negative",
        "rounded-interior-tie",
    ],
)
def test_finalize_prediction_scalar_passes(
    prediction: int,
    bit_depth: int,
    shift: int,
    expected: int,
) -> None:
    result = finalize_prediction(prediction, bit_depth=bit_depth, shift=shift)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_finalize_prediction_array_passes() -> None:
    predictions = np.array([-5, 0, 128, 255, 300], dtype=np.int64)
    before = predictions.copy()

    finalized = finalize_prediction(predictions, bit_depth=8)

    np.testing.assert_array_equal(
        finalized,
        np.array([0, 0, 128, 255, 255], dtype=np.int64),
    )
    assert finalized.dtype == np.int64
    np.testing.assert_array_equal(predictions, before)

    shifted = finalize_prediction(
        np.array([-3, 1, 2, 3, 511], dtype=np.int64),
        bit_depth=8,
        shift=1,
    )
    np.testing.assert_array_equal(
        shifted,
        np.array([0, 1, 1, 2, 255], dtype=np.int64),
    )


@pytest.mark.parametrize("bit_depth", [0, -1, -8], ids=["zero", "negative", "far-negative"])
def test_finalize_prediction_fails_for_nonpositive_bit_depth(bit_depth: int) -> None:
    with pytest.raises(ValueError, match="Bit depth must be positive"):
        finalize_prediction(100, bit_depth=bit_depth)


def test_finalize_prediction_fails_for_negative_shift() -> None:
    with pytest.raises(ValueError, match="Shift must be non-negative"):
        finalize_prediction(100, shift=-1)


def test_finalize_prediction_array_fails_for_float_dtype() -> None:
    predictions = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="value must have an integer dtype"):
        finalize_prediction(predictions)


@pytest.mark.parametrize(
    ("actual", "predicted", "expected"),
    [
        (200, 120, 80),
        (10, 30, -20),
        (0, 0, 0),
        (255, 0, 255),
        (0, 255, -255),
    ],
    ids=["positive", "negative", "zero", "max-positive", "max-negative"],
)
def test_residual_scalar_passes(actual: int, predicted: int, expected: int) -> None:
    result = residual(actual, predicted)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


@pytest.mark.parametrize(
    ("actual_kind", "predicted_kind"),
    [
        ("array", "array"),
        ("array", "scalar"),
        ("scalar", "array"),
    ],
    ids=["array-array", "array-scalar", "scalar-array"],
)
def test_residual_array_passes(actual_kind: str, predicted_kind: str) -> None:
    actual_array = np.array([0, 100, 255], dtype=np.uint8)
    predicted_array = np.array([255, 128, 0], dtype=np.int64)
    actual: int | np.ndarray = actual_array if actual_kind == "array" else 200
    predicted: int | np.ndarray = predicted_array if predicted_kind == "array" else 50

    result = residual(actual, predicted)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int64
    expected_array = np.asarray(actual, dtype=np.int64) - np.asarray(predicted, dtype=np.int64)
    np.testing.assert_array_equal(result, expected_array)


def test_residual_array_fails_for_float_dtype() -> None:
    actual = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="actual must have an integer dtype"):
        residual(actual, 1)


def test_dot_product_int64_exact_integer_cases_passes() -> None:
    assert dot_product_int64([1, 2, 3], [4, 5, 6]) == 32
    assert dot_product_int64([1, -2, 3], [-4, 5, -6]) == -32
    assert dot_product_int64([], []) == 0
    assert dot_product_int64([1 << 30, 1 << 30], [1 << 30, 1 << 30]) == 1 << 61
    assert dot_product_int64([INT64_MAX // 2], [1]) == INT64_MAX // 2

    left = np.array([1, -2, 3], dtype=np.int32)
    right = np.array([4, 5, -6], dtype=np.int16)
    assert dot_product_int64(left, right) == -24


def test_dot_product_int64_factory_stream_matches_python_sum_passes() -> None:
    stream = build_residual_stream(shape=(32,), seed=DEFAULT_SEED)
    expected = sum(int(value) * int(value) for value in stream)

    assert dot_product_int64(stream, stream) == expected


def test_dot_product_int64_fails_on_overflow() -> None:
    with pytest.raises(OverflowError, match="outside signed int64 range"):
        dot_product_int64([1 << 62, 1 << 62], [1, 1])
    with pytest.raises(OverflowError, match="outside signed int64 range"):
        dot_product_int64([-(1 << 62), -(1 << 62), -1], [1, 1, 1])


def test_dot_product_int64_fails_for_length_mismatch() -> None:
    with pytest.raises(ValueError, match="lengths must match"):
        dot_product_int64([1, 2], [1, 2, 3])


def test_dot_product_int64_fails_for_non_vector_numpy_input() -> None:
    left = np.array([[1, 2]], dtype=np.int64)
    right = np.array([1, 2], dtype=np.int64)

    with pytest.raises(ValueError, match="left must be 1-D"):
        dot_product_int64(left, right)


def test_dot_product_int64_fails_for_float_numpy_input() -> None:
    left = np.array([1.0, 2.0], dtype=np.float64)
    right = np.array([1, 2], dtype=np.int64)

    with pytest.raises(TypeError, match="left must have an integer dtype"):
        dot_product_int64(left, right)


def test_dot_product_batch_matches_row_dot_products_passes() -> None:
    left = build_residual_stream(shape=(2, 3, 4), seed=DEFAULT_SEED)
    right = build_residual_stream(shape=(4,), seed=DEFAULT_SEED + 1)
    left_before = left.copy()
    right_before = right.copy()

    result = dot_product_int64_batch(left, right)

    expected = np.array(
        [
            [dot_product_int64(left[i, j], right) for j in range(left.shape[1])]
            for i in range(left.shape[0])
        ],
        dtype=np.int64,
    )
    assert result.dtype == np.int64
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(left, left_before)
    np.testing.assert_array_equal(right, right_before)


def test_dot_product_batch_accepts_two_dimensional_left_and_sequence_right_passes() -> None:
    left = np.array([[1, -2, 3], [4, 5, -6]], dtype=np.int16)

    result = dot_product_int64_batch(left, [2, 0, -1])

    assert result.dtype == np.int64
    assert result.shape == (2,)
    np.testing.assert_array_equal(
        result,
        np.array([-1, 14], dtype=np.int64),
    )


def test_dot_product_batch_fails_for_one_dimensional_left() -> None:
    left = np.array([1, 2, 3], dtype=np.int64)

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        dot_product_int64_batch(left, [1, 1, 1])


def test_dot_product_batch_fails_for_feature_length_mismatch() -> None:
    left = np.array([[1, 2], [3, 4]], dtype=np.int64)

    with pytest.raises(ValueError, match="feature dimensions must match"):
        dot_product_int64_batch(left, [1, 2, 3])


def test_dot_product_batch_fails_for_non_vector_right() -> None:
    left = np.array([[1, 2], [3, 4]], dtype=np.int64)
    right = np.array([[1, 2]], dtype=np.int64)

    with pytest.raises(ValueError, match="right must be 1-D"):
        dot_product_int64_batch(left, right)


def test_dot_product_batch_fails_for_float_left() -> None:
    left = np.array([[1.0, 2.0]], dtype=np.float64)
    right = np.array([1, 2], dtype=np.int64)

    with pytest.raises(TypeError, match="left must have an integer dtype"):
        dot_product_int64_batch(left, right)


def test_dot_product_batch_fails_for_float_right() -> None:
    left = np.array([[1, 2]], dtype=np.int64)
    right = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="right must have an integer dtype"):
        dot_product_int64_batch(left, right)
