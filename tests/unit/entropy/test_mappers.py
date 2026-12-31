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


def test_mapper_ids_constants_and_stateless_determinism_passes() -> None:
    assert ZIGZAG_MAPPER_ID == "zigzag"
    assert ZigzagMapper.mapper_id == ZIGZAG_MAPPER_ID
    assert HYBRID_TOKEN_MAPPER_ID == "hybrid_token"
    assert HybridTokenMapper.mapper_id == HYBRID_TOKEN_MAPPER_ID
    assert (MIN_RESIDUAL, MAX_RESIDUAL) == (-255, 255)
    assert (MAX_TOKEN, ALPHABET_SIZE) == (8, 9)
    assert HybridTokenMapper.max_token == MAX_TOKEN
    assert HybridTokenMapper.alphabet_size == ALPHABET_SIZE

    stream = build_residual_stream(shape=(64,), seed=DEFAULT_SEED)
    zigzag = ZigzagMapper()
    hybrid = HybridTokenMapper()
    first_zigzag = [zigzag.encode(int(value)) for value in stream]
    first_hybrid = [hybrid.encode(int(value)) for value in stream]
    assert first_zigzag == [ZigzagMapper().encode(int(value)) for value in stream]
    assert first_hybrid == [HybridTokenMapper().encode(int(value)) for value in stream]
    assert first_zigzag == [zigzag.encode(int(value)) for value in stream]
    assert first_hybrid == [hybrid.encode(int(value)) for value in stream]


@pytest.mark.parametrize(
    ("residual", "expected"),
    [
        (0, 0),
        (-1, 1),
        (1, 2),
        (-255, 509),
        (255, 510),
    ],
    ids=["zero", "negative-one", "positive-one", "min-residual", "max-residual"],
)
def test_zigzag_golden_and_full_range_roundtrip_passes(residual: int, expected: int) -> None:
    mapper = ZigzagMapper()
    symbol = mapper.encode(residual)

    assert symbol == expected
    assert isinstance(symbol, int)
    assert not isinstance(symbol, bool)
    for value in (residual, *range(MIN_RESIDUAL, MAX_RESIDUAL + 1)):
        encoded = mapper.encode(value)
        assert encoded >= 0
        assert mapper.decode(encoded) == value


@pytest.mark.parametrize(
    ("residual", "expected"),
    [
        (0, HybridToken(token=0, sign=0, mantissa=0)),
        (1, HybridToken(token=1, sign=0, mantissa=0)),
        (-1, HybridToken(token=1, sign=1, mantissa=0)),
        (3, HybridToken(token=2, sign=0, mantissa=1)),
        (-64, HybridToken(token=7, sign=1, mantissa=0)),
        (127, HybridToken(token=7, sign=0, mantissa=63)),
        (255, HybridToken(token=8, sign=0, mantissa=127)),
        (-255, HybridToken(token=8, sign=1, mantissa=127)),
    ],
    ids=[
        "zero",
        "positive-one",
        "negative-one",
        "positive-three",
        "negative-power-of-two",
        "token-seven-max",
        "max-residual",
        "min-residual",
    ],
)
def test_hybrid_token_golden_and_full_range_roundtrip_passes(
    residual: int, expected: HybridToken
) -> None:
    mapper = HybridTokenMapper()
    token = mapper.encode(residual)

    assert token == expected
    assert isinstance(token, HybridToken)
    assert mapper.magnitude_token(residual) == token.token
    assert mapper.sign_bit(residual) == token.sign
    assert mapper.mantissa(residual) == token.mantissa
    assert token.mantissa_bit_count == max(token.token - 1, 0)
    for value in (residual, *range(MIN_RESIDUAL, MAX_RESIDUAL + 1)):
        encoded = mapper.encode(value)
        assert mapper.decode(encoded.token, encoded.sign, encoded.mantissa) == value
        assert mapper.magnitude_token(value) == encoded.token
        assert mapper.sign_bit(value) == encoded.sign
        assert mapper.mantissa(value) == encoded.mantissa


def test_mapper_non_integer_and_range_validations_fail() -> None:
    zigzag = ZigzagMapper()
    with pytest.raises(ValueError, match="must be non-negative"):
        zigzag.decode(-1)
    for operation, name in (
        (zigzag.encode, "residual"),
        (zigzag.decode, "symbol"),
    ):
        for value in (True, 1.5, "1", None):
            with pytest.raises(TypeError, match=f"{name} must be an integer"):
                operation(cast(int, value))

    hybrid = HybridTokenMapper()
    hybrid_operations: tuple[Callable[[int], object], ...] = (
        hybrid.encode,
        hybrid.magnitude_token,
        hybrid.sign_bit,
        hybrid.mantissa,
    )
    for hybrid_operation in hybrid_operations:
        for residual in (MIN_RESIDUAL - 1, MAX_RESIDUAL + 1):
            with pytest.raises(ValueError, match=r"residual must be in \[-255, 255\]"):
                hybrid_operation(residual)
    for value in (True, 1.5, "1", None):
        with pytest.raises(TypeError, match="residual must be an integer"):
            hybrid.encode(cast(int, value))
        for token, sign, mantissa in (
            (value, 0, 0),
            (1, value, 0),
            (1, 0, value),
        ):
            with pytest.raises(TypeError, match="must be an integer"):
                hybrid.decode(
                    cast(int, token),
                    cast(int, sign),
                    cast(int, mantissa),
                )

    # invalid component contracts
    mapper = HybridTokenMapper()
    cases = [
        (-1, 0, 0, r"Hybrid token must be in \[0, 8\]"),
        (9, 0, 0, r"Hybrid token must be in \[0, 8\]"),
        (1, -1, 0, "Hybrid sign bit must be 0 or 1"),
        (1, 2, 0, "Hybrid sign bit must be 0 or 1"),
        (0, 1, 0, "Zero hybrid token must not carry sign or mantissa bits"),
        (0, 0, 1, "Zero hybrid token must not carry sign or mantissa bits"),
        (1, 0, 1, r"Hybrid mantissa for token 1 must be in \[0, 0\]"),
        (2, 0, 2, r"Hybrid mantissa for token 2 must be in \[0, 1\]"),
        (8, 0, 128, r"Hybrid mantissa for token 8 must be in \[0, 127\]"),
        (8, 0, -1, r"Hybrid mantissa for token 8 must be in \[0, 127\]"),
    ]
    for token, sign, mantissa, message in cases:
        with pytest.raises(ValueError, match=message):
            mapper.decode(token, sign, mantissa)
