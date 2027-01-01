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


def _started_encoder(context_count: int = 4, alphabet_size: int = 16) -> GolombRiceBackend:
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


def _parse_metadata(metadata: bytes) -> dict[str, object]:
    parsed = json.loads(metadata.decode("utf-8"))
    assert isinstance(parsed, dict)
    return {str(key): value for key, value in parsed.items()}


def _metadata_dict(context_count: int = 4, alphabet_size: int = 16) -> dict[str, object]:
    metadata, _ = _encode_symbols([], context_count=context_count, alphabet_size=alphabet_size)
    return _parse_metadata(metadata)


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
            shape=(per_context,), seed=stream_seed, low=low, high=high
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


def test_backend_ids_limits_and_metadata_roundtrip_passes() -> None:
    backend = GolombRiceBackend()
    assert isinstance(backend, EntropyBackend)
    assert GOLOMB_RICE_BACKEND_ID == "golomb_rice"
    assert GOLOMB_RICE_MAPPER_ID == ZIGZAG_MAPPER_ID == "zigzag"
    assert backend.backend_id == GOLOMB_RICE_BACKEND_ID
    assert backend.mapper_id == GOLOMB_RICE_MAPPER_ID
    assert (MAX_K, RESCALE_THRESHOLD) == (12, 64)

    encoder = _started_encoder(context_count=5, alphabet_size=512)
    encoder.encode_symbol(17, 4)
    metadata, payload = encoder.finish()
    parsed = _parse_metadata(metadata)
    assert parsed["backend_id"] == GOLOMB_RICE_BACKEND_ID
    assert parsed["mapper_id"] == GOLOMB_RICE_MAPPER_ID
    assert parsed["context_count"] == 5
    assert parsed["alphabet_size"] == 512

    repeat = _started_encoder(context_count=5, alphabet_size=512)
    repeat.encode_symbol(17, 4)
    assert repeat.finish() == (metadata, payload)
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    assert decoder.decode_symbol(4) == 17


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (b"{not json", "not valid JSON"),
        (b"\xff\xfe", "not valid JSON"),
        (b"[]", "expected a JSON object"),
        (b'{"version":1,"version":1}', "duplicate JSON key 'version'"),
        (b'{"version":NaN}', "invalid JSON constant NaN"),
        (b'{"version":Infinity}', "invalid JSON constant Infinity"),
    ],
    ids=[
        "malformed-json",
        "invalid-utf8",
        "non-object",
        "duplicate-key",
        "nan-constant",
        "infinity-constant",
    ],
)
def test_start_decoder_rejects_malformed_metadata_fails(metadata: bytes, message: str) -> None:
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
                "Invalid Golomb-Rice coder metadata: backend_id: "
                "Input should be 'golomb_rice', 'range' or 'rans'"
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
            "Invalid Golomb-Rice coder metadata: context_count: Input should be greater than or equal to 1",
        ),
        (
            "context_count",
            True,
            "Invalid Golomb-Rice coder metadata: context_count: Input should be a valid integer",
        ),
    ],
    ids=[
        "wrong-version",
        "unknown-backend-id",
        "known-wrong-backend-id",
        "wrong-mapper-id",
        "zero-context-count",
        "bool-context-count",
    ],
)
def test_start_decoder_rejects_invalid_metadata_fields_fails(
    field: str, value: object, message: str
) -> None:
    metadata = _metadata_dict()
    metadata[field] = value
    with pytest.raises(ValueError, match=message):
        GolombRiceBackend().start_decoder(canonical_json_bytes(metadata), b"")


def test_start_decoder_rejects_missing_extra_and_non_bytes_metadata_inputs_fails() -> None:
    missing = _metadata_dict()
    del missing["context_count"]
    with pytest.raises(
        ValueError, match="Invalid Golomb-Rice coder metadata: context_count: Field required"
    ):
        GolombRiceBackend().start_decoder(canonical_json_bytes(missing), b"")

    unexpected = _metadata_dict()
    unexpected["extra"] = 1
    with pytest.raises(
        ValueError,
        match="Invalid Golomb-Rice coder metadata: extra: Extra inputs are not permitted",
    ):
        GolombRiceBackend().start_decoder(canonical_json_bytes(unexpected), b"")

    with pytest.raises(TypeError, match="coder_metadata must be bytes"):
        GolombRiceBackend().start_decoder(cast(bytes, "metadata"), b"\x80")
    with pytest.raises(TypeError, match="payload must be bytes"):
        GolombRiceBackend().start_decoder(b"{}", cast(bytes, bytearray(b"\x80")))


@pytest.mark.parametrize(
    ("a", "n", "expected"),
    [
        (1, 1, 0),
        (2, 1, 1),
        (4097, 1, 12),
        (1 << 20, 1, 12),
        (1 << 20, 1 << 20, 0),
    ],
    ids=[
        "initial",
        "fractional-boundary",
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
        (1, 0, ValueError, "n must be positive"),
        (True, 1, TypeError, "a must be an integer"),
        (1, 1.5, TypeError, "n must be an integer"),
    ],
    ids=["zero-a", "zero-n", "bool-a", "float-n"],
)
def test_derive_k_fails_for_invalid_accumulators_fails(
    a: object, n: object, error: type[Exception], message: str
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
    ids=["single-zero", "two-zero-quotients", "k-transition-0-to-1", "k-transition-0-to-2"],
)
def test_encode_payload_matches_documented_bitstream_contract_passes(
    symbols: list[int], alphabet_size: int, expected_payload: bytes
) -> None:
    _, payload = _encode_symbols([(symbol, 0) for symbol in symbols], alphabet_size=alphabet_size)
    assert payload == expected_payload


def test_rescale_and_deterministic_golden_bitstreams_roundtrip_passes() -> None:
    ones = _started_encoder(context_count=1, alphabet_size=4)
    for _ in range(RESCALE_THRESHOLD + 1):
        ones.encode_symbol(1, 0)
    metadata, payload = ones.finish()
    assert payload == bytes.fromhex("5555555555555555555555555555555540")
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    assert [decoder.decode_symbol(0) for _ in range(RESCALE_THRESHOLD + 1)] == [1] * (
        RESCALE_THRESHOLD + 1
    )

    zeros = _started_encoder(context_count=1, alphabet_size=4)
    for _ in range(RESCALE_THRESHOLD + 1):
        zeros.encode_symbol(0, 0)
    zero_metadata, zero_payload = zeros.finish()
    assert zero_payload == bytes.fromhex("ffffffffffffffff80")
    zero_decoder = GolombRiceBackend()
    zero_decoder.start_decoder(zero_metadata, zero_payload)
    assert [zero_decoder.decode_symbol(0) for _ in range(RESCALE_THRESHOLD + 1)] == [0] * (
        RESCALE_THRESHOLD + 1
    )


def test_clamped_max_k_high_symbol_golden_bitstream_roundtrips_passes() -> None:
    sequence = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 65536, 65536]
    metadata, payload = _encode_symbols([(symbol, 0) for symbol in sequence], alphabet_size=1 << 17)
    assert payload == bytes.fromhex("490410202001000800200040004000200000000000000000080000010000")
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    assert [decoder.decode_symbol(0) for _ in sequence] == sequence


def test_mixed_multi_context_stream_roundtrips_with_decode_parity_passes() -> None:
    per_context = 160
    context_count = 4
    stream, residuals, alphabet_size = _build_mixed_context_stream(DEFAULT_SEED, per_context)
    backend = _started_encoder(context_count=context_count, alphabet_size=alphabet_size)
    for symbol, context in stream:
        backend.encode_symbol(symbol, context)
    metadata, payload = backend.finish()
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    decoded_symbols = [decoder.decode_symbol(context) for _, context in stream]
    mapper = ZigzagMapper()
    assert decoded_symbols == [symbol for symbol, _ in stream]
    assert [mapper.decode(symbol) for symbol in decoded_symbols] == residuals
    assert payload


def test_encoder_decoder_lifecycle_reuse_bypass_rejection_and_no_io_passes(
    mocker: MockerFixture,
) -> None:
    backend = GolombRiceBackend()
    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.encode_symbol(0, 0)
    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.finish()
    decoder = GolombRiceBackend()
    with pytest.raises(RuntimeError, match="decoder is not active"):
        decoder.decode_symbol(0)

    backend.start_encoder(1, 4)
    backend.encode_symbol(0, 0)
    backend.finish()
    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.encode_symbol(0, 0)
    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.finish()

    first_backend = _started_encoder(context_count=2, alphabet_size=16)
    first_backend.encode_symbol(5, 0)
    first = first_backend.finish()
    first_backend.start_encoder(2, 16)
    first_backend.encode_symbol(5, 0)
    second = first_backend.finish()
    fresh = _started_encoder(context_count=2, alphabet_size=16)
    fresh.encode_symbol(5, 0)
    assert first == second == fresh.finish()

    first_metadata, first_payload = _encode_symbols([(1, 0)], alphabet_size=4)
    second_metadata, second_payload = _encode_symbols([(3, 0), (2, 0)], alphabet_size=4)
    decoder.start_decoder(first_metadata, first_payload)
    assert decoder.decode_symbol(0) == 1
    decoder.start_decoder(second_metadata, second_payload)
    assert [decoder.decode_symbol(0) for _ in range(2)] == [3, 2]

    backend = _started_encoder()
    with pytest.raises(NotImplementedError, match=r"no bypass stream.*encode_bypass"):
        backend.encode_bypass(5, 3)
    decoder_metadata, decoder_payload = _encode_symbols([])
    decoder = GolombRiceBackend()
    decoder.start_decoder(decoder_metadata, decoder_payload)
    with pytest.raises(NotImplementedError, match=r"no bypass stream.*decode_bypass"):
        decoder.decode_bypass(3)

    mocker.patch("builtins.open", side_effect=AssertionError("unexpected file I/O"))
    symbols = [(0, 0), (2, 1), (9, 0), (1, 1)]
    metadata, payload = _encode_symbols(symbols, context_count=2, alphabet_size=16)
    codec_decoder = GolombRiceBackend()
    codec_decoder.start_decoder(metadata, payload)
    assert [codec_decoder.decode_symbol(context) for _, context in symbols] == [
        symbol for symbol, _ in symbols
    ]


@pytest.mark.parametrize(
    ("context_count", "alphabet_size", "error", "message"),
    [
        (0, 16, ValueError, "context_count must be positive"),
        (True, 16, TypeError, "context_count must be an integer"),
        (1, 1.5, TypeError, "alphabet_size must be an integer"),
    ],
    ids=["zero-context-count", "bool-context-count", "float-alphabet-size"],
)
def test_start_encoder_fails_for_invalid_counts(
    context_count: object, alphabet_size: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        GolombRiceBackend().start_encoder(cast(int, context_count), cast(int, alphabet_size))


def test_encode_decode_reject_invalid_symbols_contexts_and_types_fails() -> None:
    backend = _started_encoder()
    for symbol in (-1, 16):
        with pytest.raises(ValueError, match=r"Symbol must be in \[0, 15\]"):
            backend.encode_symbol(symbol, 0)
    for context in (-1, 4):
        with pytest.raises(ValueError, match=r"Context ID must be in \[0, 3\]"):
            backend.encode_symbol(0, context)

    decoder_metadata, decoder_payload = _encode_symbols([], context_count=4)
    decoder = GolombRiceBackend()
    decoder.start_decoder(decoder_metadata, decoder_payload)
    for context in (-1, 4):
        with pytest.raises(ValueError, match=r"Context ID must be in \[0, 3\]"):
            decoder.decode_symbol(context)

    for value in (True, 1.5, "1", None, np.zeros(1, dtype=np.uint8)):
        with pytest.raises(TypeError, match="symbol must be an integer"):
            backend.encode_symbol(cast(int, value), 0)
        with pytest.raises(TypeError, match="context must be an integer"):
            backend.encode_symbol(0, cast(int, value))
        with pytest.raises(TypeError, match="context must be an integer"):
            decoder.decode_symbol(cast(int, value))


def test_decode_rejects_outside_alphabet_truncated_and_overrun_payloads_fails() -> None:
    metadata, payload = _encode_symbols([(1, 0)], alphabet_size=2)
    parsed = _parse_metadata(metadata)
    parsed["alphabet_size"] = 1
    decoder = GolombRiceBackend()
    decoder.start_decoder(canonical_json_bytes(parsed), payload)
    with pytest.raises(ValueError, match="Decoded symbol 1 is outside alphabet size 1"):
        decoder.decode_symbol(0)

    metadata, payload = _encode_symbols([(8, 0)], alphabet_size=16)
    truncated = GolombRiceBackend()
    truncated.start_decoder(metadata, payload[:1])
    with pytest.raises(ValueError, match="truncated or overrun"):
        truncated.decode_symbol(0)

    metadata, payload = _encode_symbols([(6, 0), (0, 0)], alphabet_size=16)
    remainder_truncated = GolombRiceBackend()
    remainder_truncated.start_decoder(metadata, payload[:1])
    assert remainder_truncated.decode_symbol(0) == 6
    with pytest.raises(ValueError, match="truncated or overrun"):
        remainder_truncated.decode_symbol(0)

    metadata, payload = _encode_symbols([(0, 0)], alphabet_size=16)
    overrun = GolombRiceBackend()
    overrun.start_decoder(metadata, payload)
    assert overrun.decode_symbol(0) == 0
    with pytest.raises(ValueError, match="truncated or overrun"):
        overrun.decode_symbol(0)


def test_trusted_backend_symbol_entry_points_reject_inactive_and_out_of_range_fails() -> None:
    backend = GolombRiceBackend()
    with pytest.raises(RuntimeError, match="encoder is not active"):
        backend.encode_symbol_trusted(0, 0)
    backend.start_encoder(1, 4)
    with pytest.raises(ValueError, match=r"Context ID must be in \[0, 0\]"):
        backend.encode_symbol_trusted(0, 1)
    with pytest.raises(ValueError, match=r"Symbol must be in \[0, 3\]"):
        backend.encode_symbol_trusted(4, 0)

    with pytest.raises(RuntimeError, match="decoder is not active"):
        backend.decode_symbol_trusted(0)
    metadata, payload = _encode_symbols([], context_count=1, alphabet_size=4)
    decoder = GolombRiceBackend()
    decoder.start_decoder(metadata, payload)
    with pytest.raises(ValueError, match=r"Context ID must be in \[0, 0\]"):
        decoder.decode_symbol_trusted(1)


def test_internal_bit_primitives_pack_and_read_msb_first_bits_passes() -> None:
    from jpg_compress.entropy.golomb_rice import _BitReader, _BitWriter  # noqa: PLC0415

    writer = _BitWriter()
    bits = [1, 0, 1, 1, 0, 0, 0, 1, 1]
    for bit in bits:
        writer.write_bit(bit)
    payload = writer.finish()
    assert payload == bytes([0b10110001, 0b10000000])
    reader = _BitReader(payload)
    assert [reader.read_bit() for _ in bits] == bits
    assert reader.read_bit() == 0
    empty = _BitReader(b"")
    with pytest.raises(ValueError, match="truncated or overrun"):
        empty.read_bit()
