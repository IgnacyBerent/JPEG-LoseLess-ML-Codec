import json
from typing import cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.entropy import EntropyBackend
from jpg_compress.entropy.golomb_rice import (
    GOLOMB_RICE_BACKEND_ID,
    GOLOMB_RICE_MAPPER_ID,
    MAX_K,
    RESCALE_THRESHOLD,
    GolombRiceBackend,
    derive_k,
)
from jpg_compress.entropy.mappers import ZIGZAG_MAPPER_ID, ZigzagMapper
from tests.factories import (
    DEFAULT_SEED,
    build_residual_stream,
    canonical_json_bytes,
)


def _started_encoder(
    context_count: int = 4,
    alphabet_size: int = 16,
) -> GolombRiceBackend:
    backend = GolombRiceBackend()
    backend.start_encoder(context_count, alphabet_size)
    return backend


def _encode_symbols(
    symbols: list[tuple[int, int]],
    *,
    context_count: int = 1,
    alphabet_size: int = 16,
) -> tuple[bytes, bytes]:
    backend = _started_encoder(context_count, alphabet_size)
    for symbol, context in symbols:
        backend.encode_symbol(symbol, context)
    return backend.finish()


def _started_decoder(
    context_count: int = 4,
    alphabet_size: int = 16,
) -> GolombRiceBackend:
    metadata, payload = _encode_symbols(
        [],
        context_count=context_count,
        alphabet_size=alphabet_size,
    )
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    return decoder


def _parse_metadata(metadata: bytes) -> dict[str, object]:
    parsed = json.loads(metadata.decode("utf-8"))
    assert isinstance(parsed, dict)
    return {str(key): value for key, value in parsed.items()}


def _metadata_dict(context_count: int = 4, alphabet_size: int = 16) -> dict[str, object]:
    metadata, _ = _encode_symbols(
        [],
        context_count=context_count,
        alphabet_size=alphabet_size,
    )
    return _parse_metadata(metadata)


def _state(backend: GolombRiceBackend) -> tuple[list[int], list[int]]:
    return backend._a, backend._n  # noqa: SLF001 - tests inspect adaptive A/N state directly


def _set_state(backend: GolombRiceBackend, a: int, n: int) -> None:
    backend._a = [a]  # noqa: SLF001 - tests prime adaptive state for a chosen k
    backend._n = [n]  # noqa: SLF001 - tests prime adaptive state for a chosen k


def _build_mixed_context_stream(
    seed: int,
    per_context: int,
) -> tuple[list[tuple[int, int]], list[int], int]:
    mapper = ZigzagMapper()
    context_specs = (
        (seed, -2, 2),
        (seed + 1, -100, 100),
        (seed + 2, 0, 0),
        (seed + 3, -255, 255),
    )
    residuals_by_context: list[list[int]] = []
    symbols_by_context: list[list[int]] = []
    for stream_seed, low, high in context_specs:
        residual_stream = build_residual_stream(
            shape=(per_context,),
            seed=stream_seed,
            low=low,
            high=high,
        )
        residuals = [int(value) for value in residual_stream]
        residuals_by_context.append(residuals)
        symbols_by_context.append([mapper.encode(value) for value in residuals])

    stream: list[tuple[int, int]] = []
    ordered_residuals: list[int] = []
    for index in range(per_context):
        for context in range(len(context_specs)):
            stream.append((symbols_by_context[context][index], context))
            ordered_residuals.append(residuals_by_context[context][index])

    alphabet_size = max(symbol for symbol, _ in stream) + 1
    return stream, ordered_residuals, alphabet_size


def test_backend_ids_and_limits_are_stable_passes() -> None:
    backend = GolombRiceBackend()

    assert isinstance(backend, EntropyBackend)
    assert GOLOMB_RICE_BACKEND_ID == "golomb_rice"
    assert GOLOMB_RICE_MAPPER_ID == ZIGZAG_MAPPER_ID == "zigzag"
    assert backend.backend_id == GOLOMB_RICE_BACKEND_ID
    assert backend.mapper_id == GOLOMB_RICE_MAPPER_ID
    assert (MAX_K, RESCALE_THRESHOLD) == (12, 64)


def test_metadata_roundtrips_context_count_and_ids_deterministically_passes() -> None:
    backend = _started_encoder(context_count=5, alphabet_size=512)
    backend.encode_symbol(17, 4)
    metadata, payload = backend.finish()
    parsed = _parse_metadata(metadata)

    assert parsed["backend_id"] == GOLOMB_RICE_BACKEND_ID
    assert parsed["mapper_id"] == GOLOMB_RICE_MAPPER_ID
    assert parsed["context_count"] == 5
    assert parsed["alphabet_size"] == 512

    other = _started_encoder(context_count=5, alphabet_size=512)
    other.encode_symbol(17, 4)
    assert other.finish() == (metadata, payload)

    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    assert decoder.decode_symbol(4) == 17


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (b"", "not valid JSON"),
        (b"{not json", "not valid JSON"),
        (b"\xff\xfe", "not valid JSON"),
        (b"[]", "expected a JSON object"),
    ],
    ids=["empty", "malformed-json", "invalid-utf8", "non-object"],
)
def test_start_decoder_fails_for_malformed_metadata(metadata: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GolombRiceBackend().start_decoder(metadata, b"\x80")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "version",
            2,
            "Invalid Golomb-Rice coder metadata: version: Input should be less than or equal to 1",
        ),
        (
            "backend_id",
            "other_backend",
            (
                "Invalid Golomb-Rice coder metadata: backend_id: Value error, Unknown Golomb-Rice "
                "metadata backend_id ID 'other_backend'; known IDs: golomb_rice, range, rans."
            ),
        ),
        (
            "backend_id",
            "range",
            "Golomb-Rice metadata backend_id mismatch: 'range'.",
        ),
        ("mapper_id", "hybrid_token", "mapper_id mismatch"),
        (
            "context_count",
            0,
            (
                "Invalid Golomb-Rice coder metadata: context_count: "
                "Input should be greater than or equal to 1"
            ),
        ),
        (
            "context_count",
            True,
            "Invalid Golomb-Rice coder metadata: context_count: Input should be a valid integer",
        ),
        (
            "context_count",
            2.5,
            "Invalid Golomb-Rice coder metadata: context_count: Input should be a valid integer",
        ),
        (
            "alphabet_size",
            0,
            (
                "Invalid Golomb-Rice coder metadata: alphabet_size: "
                "Input should be greater than or equal to 1"
            ),
        ),
        (
            "alphabet_size",
            -4,
            (
                "Invalid Golomb-Rice coder metadata: alphabet_size: "
                "Input should be greater than or equal to 1"
            ),
        ),
        (
            "alphabet_size",
            "16",
            "Invalid Golomb-Rice coder metadata: alphabet_size: Input should be a valid integer",
        ),
    ],
    ids=[
        "wrong-version",
        "unknown-backend-id",
        "known-wrong-backend-id",
        "wrong-mapper-id",
        "zero-context-count",
        "bool-context-count",
        "float-context-count",
        "zero-alphabet-size",
        "negative-alphabet-size",
        "string-alphabet-size",
    ],
)
def test_start_decoder_fails_for_invalid_metadata_fields(
    field: str,
    value: object,
    message: str,
) -> None:
    metadata = _metadata_dict()
    metadata[field] = value
    with pytest.raises(ValueError, match=message):
        GolombRiceBackend().start_decoder(canonical_json_bytes(metadata), b"")


def test_start_decoder_fails_for_missing_metadata_key() -> None:
    metadata = _metadata_dict()
    del metadata["context_count"]
    with pytest.raises(
        ValueError,
        match="Invalid Golomb-Rice coder metadata: context_count: Field required",
    ):
        GolombRiceBackend().start_decoder(canonical_json_bytes(metadata), b"")


def test_start_decoder_fails_for_unexpected_metadata_key() -> None:
    metadata = _metadata_dict()
    metadata["extra"] = 1
    with pytest.raises(
        ValueError,
        match="Invalid Golomb-Rice coder metadata: extra: Extra inputs are not permitted",
    ):
        GolombRiceBackend().start_decoder(canonical_json_bytes(metadata), b"")


@pytest.mark.parametrize(
    ("metadata", "payload", "message"),
    [
        ("metadata", b"\x80", "coder_metadata must be bytes"),
        (b"{}", bytearray(b"\x80"), "payload must be bytes"),
    ],
    ids=["non-bytes-metadata", "non-bytes-payload"],
)
def test_start_decoder_fails_for_non_bytes_inputs(
    metadata: object,
    payload: object,
    message: str,
) -> None:
    with pytest.raises(TypeError, match=message):
        GolombRiceBackend().start_decoder(
            cast(bytes, metadata),
            cast(bytes, payload),
        )


@pytest.mark.parametrize(
    ("a", "n", "expected"),
    [
        (1, 1, 0),
        (1, 4, 0),
        (2, 1, 1),
        (4, 2, 1),
        (3, 1, 2),
        (5, 2, 2),
        (9, 2, 3),
        (4096, 1, 12),
        (4097, 1, 12),
        (1 << 20, 1, 12),
        (1 << 20, 1 << 20, 0),
    ],
    ids=[
        "initial",
        "n-larger-than-a",
        "exact-power",
        "exact-quotient",
        "one-above-power",
        "non-power",
        "fractional-boundary",
        "max-k-boundary",
        "clamp-one-above-max",
        "clamp-huge-ratio",
        "large-balanced",
    ],
)
def test_derive_k_matches_documented_smallest_k_passes(a: int, n: int, expected: int) -> None:
    k = derive_k(a, n)

    assert k == expected
    assert isinstance(k, int)
    assert not isinstance(k, bool)


@pytest.mark.parametrize(
    ("a", "n", "error", "message"),
    [
        (0, 1, ValueError, "a must be positive"),
        (-1, 1, ValueError, "a must be positive"),
        (1, 0, ValueError, "n must be positive"),
        (1, -1, ValueError, "n must be positive"),
        (True, 1, TypeError, "a must be an integer"),
        (1, 1.5, TypeError, "n must be an integer"),
    ],
    ids=[
        "zero-a",
        "negative-a",
        "zero-n",
        "negative-n",
        "bool-a",
        "float-n",
    ],
)
def test_derive_k_fails_for_invalid_accumulators(
    a: object,
    n: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        derive_k(cast(int, a), cast(int, n))


@pytest.mark.parametrize(
    ("symbols", "alphabet_size", "expected_payload"),
    [
        ([0], 16, b"\x80"),
        ([0, 1], 16, b"\xa0"),
        ([2, 3], 16, b"\x2c"),
        ([4, 13], 16, b"\x08\xa0"),
    ],
    ids=[
        "single-zero",
        "two-zero-quotients",
        "k-transition-0-to-1",
        "k-transition-0-to-2",
    ],
)
def test_encode_payload_matches_documented_bitstream_contract_passes(
    symbols: list[int],
    alphabet_size: int,
    expected_payload: bytes,
) -> None:
    _, payload = _encode_symbols(
        [(symbol, 0) for symbol in symbols],
        alphabet_size=alphabet_size,
    )

    assert payload == expected_payload


@pytest.mark.parametrize(
    "k",
    range(MAX_K + 1),
    ids=[f"k-{k}" for k in range(MAX_K + 1)],
)
def test_encode_decode_symbol_is_exact_for_each_k_passes(k: int) -> None:
    quotient = 3
    remainder = 1 if k > 0 else 0
    symbol = (quotient << k) | remainder
    alphabet_size = symbol + 1
    bit_string = "0" * quotient + "1"
    if k > 0:
        bit_string += f"{remainder:0{k}b}"
    padded = bit_string.ljust(((len(bit_string) + 7) // 8) * 8, "0")
    expected_payload = int(padded, 2).to_bytes(len(padded) // 8, "big")

    backend = _started_encoder(context_count=1, alphabet_size=alphabet_size)
    _set_state(backend, 1 << k, 1)
    backend.encode_symbol(symbol, 0)
    metadata, payload = backend.finish()

    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    _set_state(decoder, 1 << k, 1)

    assert payload == expected_payload
    assert decoder.decode_symbol(0) == symbol


def test_encoder_and_decoder_apply_clamped_max_k_passes() -> None:
    alphabet_size = 1 << 16
    symbol = (1 << MAX_K) | 1
    backend = _started_encoder(context_count=1, alphabet_size=alphabet_size)
    _set_state(backend, 1 << 20, 1)
    backend.encode_symbol(symbol, 0)
    metadata, payload = backend.finish()

    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    _set_state(decoder, 1 << 20, 1)

    assert payload == b"\x40\x04"
    assert decoder.decode_symbol(0) == symbol


def test_update_rescales_deterministically_at_n_64_boundary_passes() -> None:
    backend = _started_encoder(context_count=1, alphabet_size=4)
    for _ in range(RESCALE_THRESHOLD - 2):
        backend.encode_symbol(1, 0)

    a_values, n_values = _state(backend)
    assert (a_values[0], n_values[0]) == (63, 63)

    backend.encode_symbol(1, 0)

    a_values, n_values = _state(backend)
    assert (a_values[0], n_values[0]) == (32, 32)


def test_rescale_keeps_accumulators_at_least_one_passes() -> None:
    backend = _started_encoder(context_count=1, alphabet_size=4)
    for _ in range(RESCALE_THRESHOLD - 1):
        backend.encode_symbol(0, 0)

    a_values, n_values = _state(backend)
    assert (a_values[0], n_values[0]) == (1, 32)


def test_encoder_and_decoder_update_context_state_identically_passes() -> None:
    symbols = [1] * (RESCALE_THRESHOLD - 1) + [7, 0, 5, 2, 9]
    backend = _started_encoder(context_count=1, alphabet_size=16)
    encoder_states = []
    for symbol in symbols:
        backend.encode_symbol(symbol, 0)
        a_values, n_values = _state(backend)
        encoder_states.append((a_values[0], n_values[0]))
    metadata, payload = backend.finish()

    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    decoder_states = []
    for _ in symbols:
        decoder.decode_symbol(0)
        a_values, n_values = _state(decoder)
        decoder_states.append((a_values[0], n_values[0]))

    assert encoder_states == decoder_states


def test_context_statistics_are_independent_passes() -> None:
    backend = _started_encoder(context_count=2, alphabet_size=16)

    backend.encode_symbol(15, 0)
    assert _state(backend) == ([16, 1], [2, 1])

    backend.encode_symbol(0, 1)
    assert _state(backend) == ([16, 1], [2, 2])

    backend.encode_symbol(3, 0)
    assert _state(backend) == ([19, 1], [3, 2])


@pytest.mark.parametrize(
    "seed",
    [DEFAULT_SEED, DEFAULT_SEED + 100],
    ids=["seed-42", "seed-142"],
)
def test_randomized_multi_context_stream_roundtrips_through_zigzag_passes(
    seed: int,
) -> None:
    per_context = 160
    context_count = 4
    stream, residuals, alphabet_size = _build_mixed_context_stream(seed, per_context)

    backend = _started_encoder(
        context_count=context_count,
        alphabet_size=alphabet_size,
    )
    for symbol, context in stream:
        backend.encode_symbol(symbol, context)
    metadata, payload = backend.finish()

    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    decoded_symbols = [decoder.decode_symbol(context) for _, context in stream]
    mapper = ZigzagMapper()

    assert decoded_symbols == [symbol for symbol, _ in stream]
    assert [mapper.decode(symbol) for symbol in decoded_symbols] == residuals
    backend_a, backend_n = _state(backend)
    assert _state(decoder) == (backend_a, backend_n)
    assert backend_n == [33] * context_count
    assert len(set(backend_a)) > 1
    assert payload


def test_encoder_lifecycle_requires_active_stream_fails() -> None:
    backend = GolombRiceBackend()
    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.encode_symbol(0, 0)
    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.finish()

    backend.start_encoder(1, 4)
    backend.encode_symbol(0, 0)
    backend.finish()

    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.encode_symbol(0, 0)
    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.finish()


def test_decoder_lifecycle_requires_start_decoder_fails() -> None:
    decoder = GolombRiceBackend()

    with pytest.raises(RuntimeError, match="decoder is not active"):
        decoder.decode_symbol(0)


@pytest.mark.parametrize(
    ("context_count", "alphabet_size", "error", "message"),
    [
        (0, 16, ValueError, "context_count must be positive"),
        (-1, 16, ValueError, "context_count must be positive"),
        (1, 0, ValueError, "alphabet_size must be positive"),
        (1, -5, ValueError, "alphabet_size must be positive"),
        (True, 16, TypeError, "context_count must be an integer"),
        (1, 1.5, TypeError, "alphabet_size must be an integer"),
    ],
    ids=[
        "zero-context-count",
        "negative-context-count",
        "zero-alphabet-size",
        "negative-alphabet-size",
        "bool-context-count",
        "float-alphabet-size",
    ],
)
def test_start_encoder_fails_for_invalid_counts(
    context_count: object,
    alphabet_size: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        GolombRiceBackend().start_encoder(
            cast(int, context_count),
            cast(int, alphabet_size),
        )


def test_start_encoder_resets_state_and_output_is_deterministic_passes() -> None:
    backend = _started_encoder(context_count=2, alphabet_size=16)
    backend.encode_symbol(5, 0)
    first = backend.finish()
    backend.start_encoder(2, 16)

    assert _state(backend) == ([1, 1], [1, 1])

    backend.encode_symbol(5, 0)
    second = backend.finish()
    fresh = _started_encoder(context_count=2, alphabet_size=16)
    fresh.encode_symbol(5, 0)

    assert first == second == fresh.finish()


def test_start_decoder_resets_state_between_streams_passes() -> None:
    first_metadata, first_payload = _encode_symbols([(1, 0)], alphabet_size=4)
    second_metadata, second_payload = _encode_symbols([(3, 0), (2, 0)], alphabet_size=4)
    decoder = GolombRiceBackend()

    decoder.start_decoder(first_metadata, first_payload)
    assert decoder.decode_symbol(0) == 1

    decoder.start_decoder(second_metadata, second_payload)

    assert _state(decoder) == ([1], [1])
    assert [decoder.decode_symbol(0) for _ in range(2)] == [3, 2]


@pytest.mark.parametrize("symbol", [-1, 16], ids=["negative", "too-large"])
def test_encode_symbol_fails_for_out_of_range_symbol(symbol: int) -> None:
    backend = _started_encoder()

    with pytest.raises(ValueError, match=r"Symbol must be in \[0, 15\]"):
        backend.encode_symbol(symbol, 0)


@pytest.mark.parametrize("context", [-1, 4], ids=["negative", "too-large"])
def test_encode_symbol_fails_for_out_of_range_context(context: int) -> None:
    backend = _started_encoder()

    with pytest.raises(ValueError, match=r"Context ID must be in \[0, 3\]"):
        backend.encode_symbol(0, context)


@pytest.mark.parametrize("context", [-1, 4], ids=["negative", "too-large"])
def test_decode_symbol_fails_for_out_of_range_context(context: int) -> None:
    decoder = _started_decoder()

    with pytest.raises(ValueError, match=r"Context ID must be in \[0, 3\]"):
        decoder.decode_symbol(context)


@pytest.mark.parametrize(
    "value",
    [True, 1.5, "1", None, np.zeros(1, dtype=np.uint8)],
    ids=["bool", "float", "string", "none", "array"],
)
def test_encode_symbol_fails_for_non_integer_symbol(value: object) -> None:
    backend = _started_encoder()

    with pytest.raises(TypeError, match="symbol must be an integer"):
        backend.encode_symbol(cast(int, value), 0)


@pytest.mark.parametrize(
    "value",
    [True, 1.5, "1", None, np.zeros(1, dtype=np.uint8)],
    ids=["bool", "float", "string", "none", "array"],
)
def test_encode_symbol_fails_for_non_integer_context(value: object) -> None:
    backend = _started_encoder()

    with pytest.raises(TypeError, match="context must be an integer"):
        backend.encode_symbol(0, cast(int, value))


@pytest.mark.parametrize(
    "value",
    [True, 1.5, "1", None, np.zeros(1, dtype=np.uint8)],
    ids=["bool", "float", "string", "none", "array"],
)
def test_decode_symbol_fails_for_non_integer_context(value: object) -> None:
    decoder = _started_decoder()

    with pytest.raises(TypeError, match="context must be an integer"):
        decoder.decode_symbol(cast(int, value))


def test_decode_symbol_outside_alphabet_fails() -> None:
    metadata, payload = _encode_symbols([(1, 0)], alphabet_size=2)
    parsed = _parse_metadata(metadata)
    parsed["alphabet_size"] = 1
    decoder = GolombRiceBackend()
    decoder.start_decoder(canonical_json_bytes(parsed), payload)

    with pytest.raises(ValueError, match="Decoded symbol 1 is outside alphabet size 1"):
        decoder.decode_symbol(0)


def test_decode_symbol_fails_for_truncated_payload() -> None:
    metadata, payload = _encode_symbols([(8, 0)], alphabet_size=16)
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload[:1])

    with pytest.raises(ValueError, match="truncated or overrun"):
        decoder.decode_symbol(0)


def test_decode_symbol_fails_for_payload_overrun() -> None:
    metadata, payload = _encode_symbols([(0, 0)], alphabet_size=16)
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)

    assert decoder.decode_symbol(0) == 0
    with pytest.raises(ValueError, match="truncated or overrun"):
        decoder.decode_symbol(0)


def test_encode_bypass_is_rejected_fails() -> None:
    backend = _started_encoder()

    with pytest.raises(NotImplementedError, match=r"no bypass stream.*encode_bypass"):
        backend.encode_bypass(5, 3)


def test_decode_bypass_is_rejected_fails() -> None:
    decoder = _started_decoder()

    with pytest.raises(NotImplementedError, match=r"no bypass stream.*decode_bypass"):
        decoder.decode_bypass(3)


def test_backend_performs_no_io_and_roundtrips_symbol_only_stream_passes(
    mocker: MockerFixture,
) -> None:
    mocker.patch("builtins.open", side_effect=AssertionError("unexpected file I/O"))
    symbols = [(0, 0), (2, 1), (9, 0), (1, 1)]
    metadata, payload = _encode_symbols(
        symbols,
        context_count=2,
        alphabet_size=16,
    )
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)

    decoded = [decoder.decode_symbol(context) for _, context in symbols]

    assert decoded == [symbol for symbol, _ in symbols]
