from collections.abc import Callable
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

    for func, args in (
        (clamp_integer, (0, 255)),
        (round_rshift, (1,)),
        (saturate_signed, (8,)),
        (saturate_int32, ()),
        (quantize_q, (4,)),
        (dequantize_q, (1,)),
        (finalize_prediction, ()),
    ):
        assert_type(func(scalar, *args), int)
        assert_type(func(array, *args), np.ndarray)
        assert_type(func(union, *args), int | np.ndarray)

    assert_type(residual(scalar, scalar), int)
    assert_type(residual(array, array), np.ndarray)
    assert_type(residual(array, scalar), np.ndarray)
    assert_type(residual(scalar, array), np.ndarray)


@pytest.mark.parametrize(
    ("value", "shift", "expected"),
    [
        (7, 0, 7),
        (4, 2, 1),
        (5, 1, 3),
        (1, 2, 0),
        (-4, 2, -1),
        (-5, 1, -3),
        (-7, 2, -2),
    ],
    ids=[
        "identity",
        "positive-exact",
        "positive-tie",
        "positive-rounds-to-zero",
        "negative-exact",
        "negative-tie",
        "negative-non-tie",
    ],
)
def test_round_rshift_golden_cases_passes(value: int, shift: int, expected: int) -> None:
    result = round_rshift(value, shift)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_round_div_golden_and_rshift_equivalence_passes() -> None:
    cases = [
        (0, 5, 0),
        (7, 3, 2),
        (8, 3, 3),
        (-7, 3, -2),
        (-8, 3, -3),
        (1, 2, 1),
        (-1, 2, -1),
        (3, 4, 1),
        (-3, 4, -1),
        (5, 4, 1),
        (-5, 4, -1),
    ]
    for numerator, denominator, expected in cases:
        result = round_div(numerator, denominator)
        assert result == expected, (numerator, denominator)
        assert isinstance(result, int)
        assert not isinstance(result, bool)

    samples = [int(value) for value in build_residual_stream(shape=(64,), seed=DEFAULT_SEED)]
    for shift in range(7):
        denominator = 1 << shift
        for value in samples:
            assert round_div(value, denominator) == round_rshift(value, shift)


def test_fixedpoint_arrays_match_scalars_and_do_not_mutate_passes() -> None:
    values = np.array(
        [-40000, -300, -6, -3, -2, -1, 0, 1, 2, 3, 6, 255, 256, 40000, 1 << 40], dtype=np.int64
    )
    before = values.copy()

    rounded = round_rshift(values, 2)
    expected_round = np.array([round_rshift(int(v), 2) for v in values], dtype=np.int64)
    np.testing.assert_array_equal(rounded, expected_round)
    np.testing.assert_array_equal(
        round_rshift(np.array([-6, -3, -2, -1, 0, 1, 2, 3, 6], dtype=np.int64), 2),
        np.array([-2, -1, -1, 0, 0, 0, 1, 1, 2], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        clamp_integer(values, 0, 255),
        np.array([0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 6, 255, 255, 255, 255], dtype=np.int64),
    )
    assert clamp_integer(-(1 << 200), -(1 << 100), 1 << 100) == -(1 << 100)
    assert clamp_integer(1 << 200, -(1 << 100), 1 << 100) == 1 << 100

    np.testing.assert_array_equal(
        saturate_signed(values, 16),
        np.array(
            [-32768, -300, -6, -3, -2, -1, 0, 1, 2, 3, 6, 255, 256, 32767, 32767], dtype=np.int64
        ),
    )
    int32_values = np.array([INT32_MIN - 1, 0, INT32_MAX + 1], dtype=np.int64)
    np.testing.assert_array_equal(
        saturate_int32(int32_values),
        np.array([INT32_MIN, 0, INT32_MAX], dtype=np.int64),
    )

    quantized = quantize_q(values, 16, bits=32)
    np.testing.assert_array_equal(
        quantized,
        np.array([quantize_q(int(v), 16, bits=32) for v in values], dtype=np.int64),
    )
    assert quantized.dtype == np.int64

    dequantized = dequantize_q(np.array([-256, -128, -1, 0, 1, 128, 511], dtype=np.int64), 8)
    np.testing.assert_array_equal(
        dequantized,
        np.array([-1, -1, 0, 0, 0, 1, 2], dtype=np.int64),
    )

    finalized = finalize_prediction(np.array([-5, 0, 128, 255, 300], dtype=np.int64))
    np.testing.assert_array_equal(finalized, np.array([0, 0, 128, 255, 255], dtype=np.int64))
    np.testing.assert_array_equal(
        finalize_prediction(np.array([-3, 1, 2, 3, 511], dtype=np.int64), shift=1),
        np.array([0, 1, 1, 2, 255], dtype=np.int64),
    )

    for actual, predicted in (
        (np.array([0, 100, 255], dtype=np.uint8), np.array([255, 128, 0], dtype=np.int64)),
        (np.array([0, 100, 255], dtype=np.uint8), 50),
        (200, np.array([255, 128, 0], dtype=np.int64)),
    ):
        result = residual(actual, predicted)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.int64
        np.testing.assert_array_equal(
            result,
            np.asarray(actual, dtype=np.int64) - np.asarray(predicted, dtype=np.int64),
        )

    assert values.dtype == np.int64
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize(
    ("value", "lower", "upper", "expected"),
    [
        (-5, 0, 255, 0),
        (0, 0, 255, 0),
        (255, 0, 255, 255),
        (300, 0, 255, 255),
    ],
    ids=["below", "lower-boundary", "upper-boundary", "above"],
)
def test_clamp_integer_scalar_boundaries_passes(
    value: int, lower: int, upper: int, expected: int
) -> None:
    result = clamp_integer(value, lower, upper)

    assert result == expected
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_saturate_signed_and_int32_golden_boundaries_passes() -> None:
    cases = [
        (-200, 8, -128),
        (-128, 8, -128),
        (127, 8, 127),
        (128, 8, 127),
        (200, 8, 127),
        (1, 1, 0),
        (-1, 1, -1),
        (INT32_MIN - 1, 32, INT32_MIN),
        (INT32_MAX + 1, 32, INT32_MAX),
        (INT64_MIN, 64, INT64_MIN),
        (INT64_MAX, 64, INT64_MAX),
    ]
    for value, bits, expected in cases:
        result = saturate_signed(value, bits)
        assert result == expected, (value, bits)
        assert isinstance(result, int)
        assert not isinstance(result, bool)

    assert (INT32_MIN, INT32_MAX) == (-(1 << 31), (1 << 31) - 1)
    assert saturate_int32(INT32_MIN - 5) == INT32_MIN
    assert saturate_int32(INT32_MAX + 5) == INT32_MAX


def test_quantize_dequantize_and_rational_q_golden_cases_passes() -> None:
    quantize_cases = [
        (0, 16, 32, 0),
        (1, 0, 32, 1),
        (-1, 0, 32, -1),
        (1, 8, 32, 256),
        (-32768, 16, 32, INT32_MIN),
        (32768, 16, 32, INT32_MAX),
        (128, 0, 8, 127),
        (-129, 0, 8, -128),
        (1 << 40, 4, 32, INT32_MAX),
    ]
    for value, fractional_bits, bits, expected in quantize_cases:
        result = quantize_q(value, fractional_bits, bits=bits)
        assert result == expected, (value, fractional_bits, bits)
        assert isinstance(result, int)
        assert not isinstance(result, bool)

    rational_cases = [
        (0, 3, 8, 32, 0),
        (1, 2, 8, 32, 128),
        (-1, 2, 8, 32, -128),
        (1, 3, 4, 32, 5),
        (-1, 3, 4, 32, -5),
        (1, 4, 1, 32, 1),
        (-1, 4, 1, 32, -1),
        (1, 2, 0, 32, 1),
        (32768, 1, 16, 32, INT32_MAX),
        (-32769, 1, 16, 32, INT32_MIN),
    ]
    for numerator, denominator, fractional_bits, bits, expected in rational_cases:
        result = quantize_rational_q(numerator, denominator, fractional_bits, bits=bits)
        assert result == expected, (numerator, denominator, fractional_bits, bits)
        assert isinstance(result, int)
        assert not isinstance(result, bool)
    with pytest.raises(ValueError, match="Denominator must be positive"):
        quantize_rational_q(1, 0, 8)

    dequantize_cases = [
        (0, 8, 0),
        (5, 0, 5),
        (-5, 0, -5),
        (127, 8, 0),
        (-127, 8, 0),
        (128, 8, 1),
        (-128, 8, -1),
        (256, 8, 1),
        (-384, 8, -2),
        (511, 8, 2),
    ]
    for value, fractional_bits, expected in dequantize_cases:
        result = dequantize_q(value, fractional_bits)
        assert result == expected, (value, fractional_bits)
        assert isinstance(result, int)
        assert not isinstance(result, bool)


def test_finalize_prediction_and_residual_golden_cases_passes() -> None:
    finalize_cases = [
        (0, 8, 0, 0),
        (128, 8, 0, 128),
        (255, 8, 0, 255),
        (256, 8, 0, 255),
        (-1, 8, 0, 0),
        (65535, 16, 0, 65535),
        (65536, 16, 0, 65535),
        (1, 8, 1, 1),
        (3, 8, 1, 2),
        (509, 8, 1, 255),
        (2, 8, 2, 1),
        (-2, 8, 2, 0),
        (383, 8, 1, 192),
    ]
    for prediction, bit_depth, shift, expected in finalize_cases:
        result = finalize_prediction(prediction, bit_depth=bit_depth, shift=shift)
        assert result == expected, (prediction, bit_depth, shift)
        assert isinstance(result, int)
        assert not isinstance(result, bool)

    for actual, predicted, expected in (
        (200, 120, 80),
        (10, 30, -20),
        (0, 0, 0),
        (255, 0, 255),
        (0, 255, -255),
    ):
        result = residual(actual, predicted)
        assert result == expected
        assert isinstance(result, int)
        assert not isinstance(result, bool)


@pytest.mark.parametrize(
    ("operation", "error_class", "message"),
    [
        (lambda: round_rshift(5, -1), ValueError, "Shift must be non-negative"),
        (
            lambda: round_rshift(np.array([1.0, 2.0]), 1),
            TypeError,
            "value must have an integer dtype",
        ),
        (
            lambda: round_rshift(np.array([1, 2], dtype=np.int64), 63),
            OverflowError,
            "at most 62 bits",
        ),
        (lambda: round_div(5, 0), ValueError, "Denominator must be positive"),
        (lambda: clamp_integer(7, 10, 5), ValueError, "lower 10 exceeds upper 5"),
        (
            lambda: clamp_integer(np.array([1.0]), 0, 255),
            TypeError,
            "value must have an integer dtype",
        ),
        (
            lambda: clamp_integer(np.array([0, 1], dtype=np.int64), -(1 << 70), 1 << 70),
            OverflowError,
            "do not fit in signed int64",
        ),
        (lambda: saturate_signed(1, 0), ValueError, "Signed storage width must be positive"),
        (
            lambda: saturate_signed(np.array([0, 1], dtype=np.int64), 65),
            OverflowError,
            "must be <= 64 bits",
        ),
        (
            lambda: dequantize_q(16, -1),
            ValueError,
            "Shift must be non-negative",
        ),
        (lambda: quantize_q(1, -1, bits=32), ValueError, "Fractional bits must satisfy"),
        (lambda: quantize_q(1, 32, bits=32), ValueError, "Fractional bits must satisfy"),
        (lambda: quantize_q(1, 33, bits=32), ValueError, "Fractional bits must satisfy"),
        (lambda: quantize_q(1, 0, bits=0), ValueError, "Signed storage width must be positive"),
        (lambda: quantize_q(1, 0, bits=-8), ValueError, "Signed storage width must be positive"),
        (
            lambda: quantize_q(np.array([0, 1], dtype=np.int64), 0, bits=65),
            OverflowError,
            "must fit in signed int64",
        ),
        (
            lambda: quantize_q(np.array([1.0]), 8),
            TypeError,
            "value must have an integer dtype",
        ),
        (
            lambda: quantize_rational_q(1, 2, -1, bits=32),
            ValueError,
            "Fractional bits must satisfy",
        ),
        (
            lambda: quantize_rational_q(1, 2, 32, bits=32),
            ValueError,
            "Fractional bits must satisfy",
        ),
        (
            lambda: quantize_rational_q(1, 2, 0, bits=0),
            ValueError,
            "Signed storage width must be positive",
        ),
        (
            lambda: quantize_rational_q(1, -1, 8),
            ValueError,
            "Denominator must be positive",
        ),
        (
            lambda: saturate_int32(np.array([1.0])),
            TypeError,
            "value must have an integer dtype",
        ),
        (lambda: finalize_prediction(100, bit_depth=0), ValueError, "Bit depth must be positive"),
        (lambda: finalize_prediction(100, shift=-1), ValueError, "Shift must be non-negative"),
        (
            lambda: finalize_prediction(np.array([1.0])),
            TypeError,
            "value must have an integer dtype",
        ),
        (
            lambda: residual(np.array([1.0]), 1),
            TypeError,
            "actual must have an integer dtype",
        ),
    ],
    ids=[
        "round-rshift-negative-shift",
        "round-rshift-float-dtype",
        "round-rshift-overflow",
        "round-div-zero-denominator",
        "clamp-inverted-bounds",
        "clamp-float-dtype",
        "clamp-bounds-overflow",
        "saturate-nonpositive-bits",
        "saturate-width-overflow",
        "dequantize-negative-fractional-bits",
        "quantize-negative-fractional-bits",
        "quantize-fractional-bits-equal-width",
        "quantize-fractional-bits-above-width",
        "quantize-zero-width",
        "quantize-negative-width",
        "quantize-array-width-overflow",
        "quantize-float-array",
        "rational-negative-fractional-bits",
        "rational-fractional-bits-equal-width",
        "rational-zero-width",
        "rational-negative-denominator",
        "saturate-int32-float-array",
        "finalize-nonpositive-bit-depth",
        "finalize-negative-shift",
        "finalize-float-array",
        "residual-float-dtype",
    ],
)
def test_fixedpoint_numeric_helpers_reject_invalid_inputs_fails(
    operation: Callable[[], object], error_class: type[Exception], message: str
) -> None:
    with pytest.raises(error_class, match=message):
        operation()


def test_dot_product_int64_golden_and_batch_parity_passes() -> None:
    assert dot_product_int64([1, 2, 3], [4, 5, 6]) == 32
    assert dot_product_int64([1, -2, 3], [-4, 5, -6]) == -32
    assert dot_product_int64([], []) == 0
    assert dot_product_int64([1 << 30, 1 << 30], [1 << 30, 1 << 30]) == 1 << 61
    assert dot_product_int64([INT64_MAX // 2], [1]) == INT64_MAX // 2
    left = np.array([1, -2, 3], dtype=np.int32)
    right = np.array([4, 5, -6], dtype=np.int16)
    assert dot_product_int64(left, right) == -24

    stream = build_residual_stream(shape=(32,), seed=DEFAULT_SEED)
    assert dot_product_int64(stream, stream) == sum(int(value) ** 2 for value in stream)

    batch_left = build_residual_stream(shape=(2, 3, 4), seed=DEFAULT_SEED)
    batch_right = build_residual_stream(shape=(4,), seed=DEFAULT_SEED + 1)
    left_before, right_before = batch_left.copy(), batch_right.copy()
    result = dot_product_int64_batch(batch_left, batch_right)
    expected = np.array(
        [
            [dot_product_int64(batch_left[i, j], batch_right) for j in range(batch_left.shape[1])]
            for i in range(batch_left.shape[0])
        ],
        dtype=np.int64,
    )
    assert result.dtype == np.int64
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(batch_left, left_before)
    np.testing.assert_array_equal(batch_right, right_before)
    np.testing.assert_array_equal(
        dot_product_int64_batch(np.array([[1, -2, 3], [4, 5, -6]], dtype=np.int16), [2, 0, -1]),
        np.array([-1, 14], dtype=np.int64),
    )


@pytest.mark.parametrize(
    "case",
    [
        "scalar-overflow",
        "scalar-length",
        "scalar-non-vector",
        "scalar-float",
        "batch-shapes",
        "batch-float",
    ],
    ids=[
        "scalar-overflow",
        "scalar-length",
        "scalar-non-vector",
        "scalar-float",
        "batch-shapes",
        "batch-float",
    ],
)
def test_dot_product_rejects_invalid_inputs_fails(case: str) -> None:
    if case == "scalar-overflow":
        with pytest.raises(OverflowError, match="outside signed int64 range"):
            dot_product_int64([1 << 62, 1 << 62], [1, 1])
        with pytest.raises(OverflowError, match="outside signed int64 range"):
            dot_product_int64([-(1 << 62), -(1 << 62), -1], [1, 1, 1])
    elif case == "scalar-length":
        with pytest.raises(ValueError, match="lengths must match"):
            dot_product_int64([1, 2], [1, 2, 3])
    elif case == "scalar-non-vector":
        with pytest.raises(ValueError, match="left must be 1-D"):
            dot_product_int64(np.array([[1, 2]], dtype=np.int64), np.array([1, 2], dtype=np.int64))
    elif case == "scalar-float":
        with pytest.raises(TypeError, match="left must have an integer dtype"):
            dot_product_int64(np.array([1.0, 2.0]), np.array([1, 2], dtype=np.int64))
    elif case == "batch-shapes":
        left = np.array([[1, 2], [3, 4]], dtype=np.int64)
        with pytest.raises(ValueError, match="at least 2 dimensions"):
            dot_product_int64_batch(np.array([1, 2, 3], dtype=np.int64), [1, 1, 1])
        with pytest.raises(ValueError, match="feature dimensions must match"):
            dot_product_int64_batch(left, [1, 2, 3])
        with pytest.raises(ValueError, match="right must be 1-D"):
            dot_product_int64_batch(left, np.array([[1, 2]], dtype=np.int64))
    else:
        left = np.array([[1, 2]], dtype=np.int64)
        with pytest.raises(TypeError, match="left must have an integer dtype"):
            dot_product_int64_batch(np.array([[1.0, 2.0]]), np.array([1, 2], dtype=np.int64))
        with pytest.raises(TypeError, match="right must have an integer dtype"):
            dot_product_int64_batch(left, np.array([1.0, 2.0]))
