from collections.abc import Callable
from typing import cast

import pytest

from jpg_compress.entropy.mappers import (
    ALPHABET_SIZE,
    HYBRID_TOKEN_MAPPER_ID,
    MAX_RESIDUAL,
    MAX_TOKEN,
    MIN_RESIDUAL,
    ZIGZAG_MAPPER_ID,
    HybridToken,
    HybridTokenMapper,
    ZigzagMapper,
)
from tests.factories import DEFAULT_SEED, build_residual_stream


def test_mapper_ids_and_constants_are_stable_passes() -> None:
    assert ZIGZAG_MAPPER_ID == "zigzag"
    assert ZigzagMapper.mapper_id == ZIGZAG_MAPPER_ID
    assert HYBRID_TOKEN_MAPPER_ID == "hybrid_token"
    assert HybridTokenMapper.mapper_id == HYBRID_TOKEN_MAPPER_ID
    assert (MIN_RESIDUAL, MAX_RESIDUAL) == (-255, 255)
    assert (MAX_TOKEN, ALPHABET_SIZE) == (8, 9)
    assert HybridTokenMapper.max_token == MAX_TOKEN
    assert HybridTokenMapper.alphabet_size == ALPHABET_SIZE


@pytest.mark.parametrize(
    ("residual", "expected"),
    [
        (0, 0),
        (-1, 1),
        (1, 2),
        (-2, 3),
        (2, 4),
        (-255, 509),
        (255, 510),
    ],
    ids=[
        "zero",
        "negative-one",
        "positive-one",
        "negative-two",
        "positive-two",
        "min-residual",
        "max-residual",
    ],
)
def test_zigzag_encode_follows_jpeg_ls_order_passes(residual: int, expected: int) -> None:
    symbol = ZigzagMapper().encode(residual)

    assert symbol == expected
    assert isinstance(symbol, int)
    assert not isinstance(symbol, bool)


def test_zigzag_roundtrip_is_exact_over_supported_range_passes() -> None:
    mapper = ZigzagMapper()

    for residual in range(MIN_RESIDUAL, MAX_RESIDUAL + 1):
        symbol = mapper.encode(residual)

        assert symbol >= 0
        assert mapper.decode(symbol) == residual


@pytest.mark.parametrize(
    "symbol",
    [-1, -2, -510],
    ids=["minus-one", "minus-two", "far-negative"],
)
def test_zigzag_decode_fails_for_negative_symbol(symbol: int) -> None:
    with pytest.raises(ValueError, match="must be non-negative"):
        ZigzagMapper().decode(symbol)


@pytest.mark.parametrize(
    ("operation", "name"),
    [
        (lambda value: ZigzagMapper().encode(cast(int, value)), "residual"),
        (lambda value: ZigzagMapper().decode(cast(int, value)), "symbol"),
    ],
    ids=["encode", "decode"],
)
@pytest.mark.parametrize(
    "value",
    [True, False, 1.5, "1", None],
    ids=["true", "false", "float", "string", "none"],
)
def test_zigzag_fails_for_non_integer_inputs(
    operation: Callable[[object], object],
    name: str,
    value: object,
) -> None:
    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        operation(value)


@pytest.mark.parametrize(
    ("residual", "expected"),
    [
        (0, HybridToken(token=0, sign=0, mantissa=0)),
        (1, HybridToken(token=1, sign=0, mantissa=0)),
        (-1, HybridToken(token=1, sign=1, mantissa=0)),
        (2, HybridToken(token=2, sign=0, mantissa=0)),
        (-2, HybridToken(token=2, sign=1, mantissa=0)),
        (3, HybridToken(token=2, sign=0, mantissa=1)),
        (-3, HybridToken(token=2, sign=1, mantissa=1)),
        (4, HybridToken(token=3, sign=0, mantissa=0)),
        (-4, HybridToken(token=3, sign=1, mantissa=0)),
        (64, HybridToken(token=7, sign=0, mantissa=0)),
        (-64, HybridToken(token=7, sign=1, mantissa=0)),
        (127, HybridToken(token=7, sign=0, mantissa=63)),
        (-127, HybridToken(token=7, sign=1, mantissa=63)),
        (128, HybridToken(token=8, sign=0, mantissa=0)),
        (-128, HybridToken(token=8, sign=1, mantissa=0)),
        (255, HybridToken(token=8, sign=0, mantissa=127)),
        (-255, HybridToken(token=8, sign=1, mantissa=127)),
    ],
    ids=[
        "zero",
        "positive-one",
        "negative-one",
        "positive-power-two-1",
        "negative-power-two-1",
        "positive-three",
        "negative-three",
        "positive-power-two-2",
        "negative-power-two-2",
        "positive-power-two-6",
        "negative-power-two-6",
        "positive-max-token-7",
        "negative-max-token-7",
        "positive-power-two-7",
        "negative-power-two-7",
        "max-residual",
        "min-residual",
    ],
)
def test_hybrid_token_encode_matches_definition_passes(
    residual: int,
    expected: HybridToken,
) -> None:
    token = HybridTokenMapper().encode(residual)

    assert token == expected
    assert isinstance(token, HybridToken)


def test_hybrid_token_roundtrip_is_exact_over_supported_range_passes() -> None:
    mapper = HybridTokenMapper()

    for residual in range(MIN_RESIDUAL, MAX_RESIDUAL + 1):
        token = mapper.encode(residual)

        assert mapper.decode(token.token, token.sign, token.mantissa) == residual
        if residual == 0:
            assert token == HybridToken(token=0, sign=0, mantissa=0)
            continue
        expected_token = abs(residual).bit_length()
        expected_mantissa = abs(residual) - (1 << (expected_token - 1))
        assert token.token == expected_token
        assert token.sign == (1 if residual < 0 else 0)
        assert token.mantissa == expected_mantissa
        assert token.mantissa == abs(residual) & ((1 << (expected_token - 1)) - 1)


def test_hybrid_token_component_accessors_match_encode_passes() -> None:
    mapper = HybridTokenMapper()
    stream = build_residual_stream(shape=(128,), seed=DEFAULT_SEED)

    for raw in stream:
        residual = int(raw)
        token = mapper.encode(residual)

        assert mapper.magnitude_token(residual) == token.token
        assert mapper.sign_bit(residual) == token.sign
        assert mapper.mantissa(residual) == token.mantissa
        assert token.mantissa_bit_count == max(token.token - 1, 0)


@pytest.mark.parametrize(
    "operation",
    [
        lambda mapper, value: mapper.encode(value),
        lambda mapper, value: mapper.magnitude_token(value),
        lambda mapper, value: mapper.sign_bit(value),
        lambda mapper, value: mapper.mantissa(value),
    ],
    ids=["encode", "magnitude-token", "sign-bit", "mantissa"],
)
@pytest.mark.parametrize(
    "residual",
    [MIN_RESIDUAL - 1, MAX_RESIDUAL + 1],
    ids=["below-min", "above-max"],
)
def test_hybrid_token_operations_fail_for_out_of_range_residuals(
    operation: Callable[[HybridTokenMapper, int], object],
    residual: int,
) -> None:
    with pytest.raises(ValueError, match=r"residual must be in \[-255, 255\]"):
        operation(HybridTokenMapper(), residual)


@pytest.mark.parametrize(
    "value",
    [True, 1.5, "1", None],
    ids=["bool", "float", "string", "none"],
)
def test_hybrid_token_encode_fails_for_non_integer_residual(value: object) -> None:
    with pytest.raises(TypeError, match="residual must be an integer"):
        HybridTokenMapper().encode(cast(int, value))


@pytest.mark.parametrize("component", ["token", "sign", "mantissa"])
@pytest.mark.parametrize(
    "value",
    [True, 1.5, "0"],
    ids=["bool", "float", "string"],
)
def test_hybrid_token_decode_fails_for_non_integer_components(
    component: str,
    value: object,
) -> None:
    components: dict[str, object] = {"token": 1, "sign": 0, "mantissa": 0}
    components[component] = value

    with pytest.raises(TypeError, match=f"{component} must be an integer"):
        HybridTokenMapper().decode(
            cast(int, components["token"]),
            cast(int, components["sign"]),
            cast(int, components["mantissa"]),
        )


@pytest.mark.parametrize(
    ("token", "sign", "mantissa", "message"),
    [
        (-1, 0, 0, "Hybrid token must be in \\[0, 8\\]"),
        (9, 0, 0, "Hybrid token must be in \\[0, 8\\]"),
        (1, -1, 0, "Hybrid sign bit must be 0 or 1"),
        (1, 2, 0, "Hybrid sign bit must be 0 or 1"),
        (0, 1, 0, "Zero hybrid token must not carry sign or mantissa bits"),
        (0, 0, 1, "Zero hybrid token must not carry sign or mantissa bits"),
        (1, 0, 1, "Hybrid mantissa for token 1 must be in \\[0, 0\\]"),
        (2, 0, 2, "Hybrid mantissa for token 2 must be in \\[0, 1\\]"),
        (8, 0, 128, "Hybrid mantissa for token 8 must be in \\[0, 127\\]"),
        (8, 0, -1, "Hybrid mantissa for token 8 must be in \\[0, 127\\]"),
    ],
    ids=[
        "negative-token",
        "token-above-max",
        "negative-sign",
        "sign-above-one",
        "zero-token-with-sign",
        "zero-token-with-mantissa",
        "token-1-mantissa-above-range",
        "token-2-mantissa-above-range",
        "token-8-mantissa-above-range",
        "negative-mantissa",
    ],
)
def test_hybrid_token_decode_fails_for_invalid_components(
    token: int,
    sign: int,
    mantissa: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        HybridTokenMapper().decode(token, sign, mantissa)


def test_mappers_are_stateless_and_deterministic_passes() -> None:
    stream = build_residual_stream(shape=(64,), seed=DEFAULT_SEED)
    zigzag = ZigzagMapper()
    hybrid = HybridTokenMapper()

    first_zigzag = [zigzag.encode(int(value)) for value in stream]
    first_hybrid = [hybrid.encode(int(value)) for value in stream]

    assert first_zigzag == [ZigzagMapper().encode(int(value)) for value in stream]
    assert first_hybrid == [HybridTokenMapper().encode(int(value)) for value in stream]
    assert first_zigzag == [zigzag.encode(int(value)) for value in stream]
    assert first_hybrid == [hybrid.encode(int(value)) for value in stream]
