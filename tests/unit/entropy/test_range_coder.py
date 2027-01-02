import json
import re
from typing import cast

import pytest
from pytest_mock import MockerFixture

from jpg_compress.entropy import EntropyBackend
from jpg_compress.entropy.mappers import HYBRID_TOKEN_MAPPER_ID, HybridTokenMapper
from jpg_compress.entropy.range_coder import (
    METADATA_VERSION,
    RANGE_BACKEND_ID,
    RANGE_CODER_BITS,
    RANGE_MAPPER_ID,
    RESCALE_THRESHOLD,
    RangeBackend,
)
from tests.factories import (
    DEFAULT_SEED,
    build_residual_stream,
    canonical_json_bytes,
    make_rng,
)


def _started_encoder(context_count: int = 1, alphabet_size: int = 16) -> RangeBackend:
    backend = RangeBackend()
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


def _adaptive_state(backend: RangeBackend) -> tuple[list[list[int]], list[int]]:
    frequencies = backend._frequencies  # noqa: SLF001 - pin adaptive-state symmetry
    totals = backend._totals  # noqa: SLF001 - pin adaptive-state symmetry
    return frequencies, totals


def test_backend_ids_constants_and_metadata_roundtrip_passes() -> None:
    backend = RangeBackend()
    assert isinstance(backend, EntropyBackend)
    assert RANGE_BACKEND_ID == "range"
    assert RANGE_MAPPER_ID == HYBRID_TOKEN_MAPPER_ID == "hybrid_token"
    assert backend.backend_id == RANGE_BACKEND_ID
    assert backend.mapper_id == RANGE_MAPPER_ID
    assert (METADATA_VERSION, RESCALE_THRESHOLD, RANGE_CODER_BITS) == (1, 4096, 32)

    encoder = _started_encoder(context_count=5, alphabet_size=512)
    encoder.encode_symbol(17, 4)
    encoder.encode_bypass(0b101, 3)
    metadata, payload = encoder.finish()
    parsed = _parse_metadata(metadata)
    assert set(parsed) == {
        "version",
        "backend_id",
        "mapper_id",
        "context_count",
        "alphabet_size",
        "symbol_count",
        "range_stream_length",
        "bypass_stream_length",
        "bypass_bit_count",
    }
    assert parsed["version"] == METADATA_VERSION
    assert parsed["backend_id"] == RANGE_BACKEND_ID
    assert parsed["mapper_id"] == RANGE_MAPPER_ID
    assert parsed["context_count"] == 5
    assert parsed["alphabet_size"] == 512
    assert parsed["symbol_count"] == 1
    assert parsed["bypass_bit_count"] == 3
    assert parsed["bypass_stream_length"] == 1
    range_length = cast(int, parsed["range_stream_length"])
    assert range_length >= 5
    assert range_length + 1 == len(payload)
    assert payload[range_length:] == b"\xa0"
    assert metadata == canonical_json_bytes(parsed)

    repeat = _started_encoder(context_count=5, alphabet_size=512)
    repeat.encode_symbol(17, 4)
    repeat.encode_bypass(0b101, 3)
    assert repeat.finish() == (metadata, payload)
    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    assert decoder.decode_symbol(4) == 17
    assert decoder.decode_bypass(3) == 0b101


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (b"{not json", "Invalid range coder metadata: not valid JSON."),
        (b"\xff\xfe", "Invalid range coder metadata: not valid JSON."),
        (b"[]", "Invalid range coder metadata: expected a JSON object."),
        (
            b'{"version":1,"version":1}',
            "Invalid range coder metadata: duplicate JSON key 'version'.",
        ),
        (b'{"version":NaN}', "Invalid range coder metadata: invalid JSON constant NaN."),
        (b'{"version":Infinity}', "Invalid range coder metadata: invalid JSON constant Infinity."),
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
    with pytest.raises(ValueError, match=re.escape(message)):
        RangeBackend().start_decoder(metadata, b"\x00" * 5)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "version",
            2,
            "Invalid range coder metadata: version: Input should be less than or equal to 1",
        ),
        (
            "version",
            True,
            "Invalid range coder metadata: version: Input should be a valid integer",
        ),
        (
            "backend_id",
            "other_backend",
            (
                "Invalid range coder metadata: backend_id: "
                "Input should be 'golomb_rice', 'range' or 'rans'"
            ),
        ),
        (
            "backend_id",
            "golomb_rice",
            "Range coder metadata backend_id mismatch: 'golomb_rice'.",
        ),
        (
            "backend_id",
            "rans",
            "Range coder metadata backend_id mismatch: 'rans'.",
        ),
        (
            "mapper_id",
            "zigzag",
            "Range coder metadata mapper_id mismatch: 'zigzag'.",
        ),
        (
            "mapper_id",
            "bogus",
            "Invalid range coder metadata: mapper_id: Input should be 'zigzag' or 'hybrid_token'",
        ),
        (
            "context_count",
            0,
            (
                "Invalid range coder metadata: context_count: "
                "Input should be greater than or equal to 1"
            ),
        ),
        (
            "context_count",
            True,
            ("Invalid range coder metadata: context_count: Input should be a valid integer"),
        ),
        (
            "alphabet_size",
            0,
            (
                "Invalid range coder metadata: alphabet_size: "
                "Input should be greater than or equal to 1"
            ),
        ),
        (
            "symbol_count",
            -1,
            (
                "Invalid range coder metadata: symbol_count: "
                "Input should be greater than or equal to 0"
            ),
        ),
        (
            "range_stream_length",
            -1,
            (
                "Invalid range coder metadata: range_stream_length: "
                "Input should be greater than or equal to 0"
            ),
        ),
        (
            "bypass_stream_length",
            -1,
            (
                "Invalid range coder metadata: bypass_stream_length: "
                "Input should be greater than or equal to 0"
            ),
        ),
        (
            "bypass_bit_count",
            -1,
            (
                "Invalid range coder metadata: bypass_bit_count: "
                "Input should be greater than or equal to 0"
            ),
        ),
    ],
    ids=[
        "wrong-version",
        "bool-version",
        "unknown-backend-id",
        "golomb-rice-backend-id",
        "rans-backend-id",
        "zigzag-mapper-id",
        "unknown-mapper-id",
        "zero-context-count",
        "bool-context-count",
        "zero-alphabet-size",
        "negative-symbol-count",
        "negative-range-length",
        "negative-bypass-length",
        "negative-bypass-bit-count",
    ],
)
def test_start_decoder_rejects_invalid_metadata_fields_fails(
    field: str, value: object, message: str
) -> None:
    metadata = _metadata_dict()
    metadata[field] = value
    with pytest.raises(ValueError, match=re.escape(message)):
        RangeBackend().start_decoder(canonical_json_bytes(metadata), b"")


def test_start_decoder_rejects_missing_extra_and_non_bytes_metadata_inputs_fails() -> None:
    missing = _metadata_dict()
    del missing["context_count"]
    with pytest.raises(
        ValueError,
        match=re.escape("Invalid range coder metadata: context_count: Field required"),
    ):
        RangeBackend().start_decoder(canonical_json_bytes(missing), b"")

    unexpected = _metadata_dict()
    unexpected["extra"] = 1
    with pytest.raises(
        ValueError,
        match=re.escape("Invalid range coder metadata: extra: Extra inputs are not permitted"),
    ):
        RangeBackend().start_decoder(canonical_json_bytes(unexpected), b"")

    with pytest.raises(TypeError, match="coder_metadata must be bytes"):
        RangeBackend().start_decoder(cast(bytes, "metadata"), b"\x00" * 5)
    with pytest.raises(TypeError, match="payload must be bytes"):
        RangeBackend().start_decoder(b"{}", cast(bytes, bytearray(b"\x00" * 5)))


def test_start_decoder_rejects_invalid_payload_framing_fails() -> None:
    metadata, _ = _encode_symbols([(0, 0)], context_count=1, alphabet_size=4)
    parsed = _parse_metadata(metadata)

    short_range = dict(parsed)
    short_range["range_stream_length"] = 4
    with pytest.raises(
        ValueError,
        match=re.escape("range_stream_length must be at least 5"),
    ):
        RangeBackend().start_decoder(canonical_json_bytes(short_range), b"")

    mismatched_bypass = dict(parsed)
    mismatched_bypass["bypass_bit_count"] = 3
    mismatched_bypass["bypass_stream_length"] = 0
    with pytest.raises(
        ValueError,
        match=re.escape("bypass_stream_length does not match bypass_bit_count"),
    ):
        RangeBackend().start_decoder(canonical_json_bytes(mismatched_bypass), b"")


@pytest.mark.parametrize(
    "length_adjustment",
    [-1, 1],
    ids=["shorter-payload", "longer-payload"],
)
def test_start_decoder_rejects_mismatched_payload_length_fails(length_adjustment: int) -> None:
    metadata, payload = _encode_symbols([(0, 0), (1, 0)], context_count=2, alphabet_size=4)
    altered = (
        payload[:length_adjustment]
        if length_adjustment < 0
        else payload + b"\x00" * length_adjustment
    )
    with pytest.raises(ValueError, match="payload length mismatch"):
        RangeBackend().start_decoder(metadata, altered)


def test_start_decoder_rejects_nonzero_bypass_padding_bits_fails() -> None:
    encoder = _started_encoder(context_count=1, alphabet_size=4)
    encoder.encode_symbol(1, 0)
    encoder.encode_bypass(0b101, 3)
    metadata, payload = encoder.finish()
    parsed = _parse_metadata(metadata)
    range_length = cast(int, parsed["range_stream_length"])
    assert payload[range_length:] == b"\xa0"
    corrupted = payload[:range_length] + bytes([payload[range_length] | 0x01])
    with pytest.raises(ValueError, match="bypass stream padding bits must be zero"):
        RangeBackend().start_decoder(metadata, corrupted)


@pytest.mark.parametrize(
    ("context_count", "alphabet_size", "symbols"),
    [
        (1, 1, [(0, 0)] * 8),
        (
            1,
            16,
            [(symbol, 0) for symbol in [0, 15, 0, 7, 8, 14, 1, 15, 0, 15]],
        ),
        (
            1,
            512,
            [(symbol, 0) for symbol in [0, 1, 255, 256, 511, 510, 2, 509, 0, 511]],
        ),
        (
            3,
            9,
            ([(0, 0)] * 40 + [(8, 0)] * 3 + [(1, 0)] * 2 + [(4, 2)] * 4 + [(7, 1)]),
        ),
        (
            3,
            9,
            [(index % 9, index % 3) for index in range(90)],
        ),
    ],
    ids=[
        "single-symbol-alphabet",
        "letters-at-alphabet-boundaries",
        "wide-alphabet-boundaries",
        "skewed-multi-context",
        "uniform-multi-context",
    ],
)
def test_symbol_streams_roundtrip_exactly_passes(
    context_count: int,
    alphabet_size: int,
    symbols: list[tuple[int, int]],
) -> None:
    encoder = _started_encoder(context_count=context_count, alphabet_size=alphabet_size)
    for symbol, context in symbols:
        encoder.encode_symbol(symbol, context)
    metadata, payload = encoder.finish()
    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    decoded = [decoder.decode_symbol(context) for _, context in symbols]
    assert decoded == [symbol for symbol, _ in symbols]
    assert all(type(value) is int for value in decoded)


@pytest.mark.parametrize(
    ("seed", "context_count", "alphabet_size", "symbol_count"),
    [
        (DEFAULT_SEED, 1, 9, 5000),
        (DEFAULT_SEED + 1, 4, 17, 6000),
    ],
    ids=["single-context-5000", "four-contexts-6000"],
)
def test_long_randomized_symbol_streams_roundtrip_passes(
    seed: int,
    context_count: int,
    alphabet_size: int,
    symbol_count: int,
) -> None:
    rng = make_rng(seed)
    symbols = [
        (int(rng.integers(0, alphabet_size)), int(rng.integers(0, context_count)))
        for _ in range(symbol_count)
    ]
    encoder = _started_encoder(context_count=context_count, alphabet_size=alphabet_size)
    for symbol, context in symbols:
        encoder.encode_symbol(symbol, context)
    metadata, payload = encoder.finish()
    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    decoded = [decoder.decode_symbol(context) for _, context in symbols]
    assert decoded == [symbol for symbol, _ in symbols]


@pytest.mark.parametrize(
    ("alphabet_size", "sequence"),
    [
        (2, [1, 0] * 100),
        (2, [0, 1] * 100),
        (512, [511] * 100),
    ],
    ids=[
        "alternating-high-low-binary",
        "alternating-low-high-binary",
        "max-symbol-wide-alphabet",
    ],
)
def test_carry_sensitive_sequences_roundtrip_passes(
    alphabet_size: int, sequence: list[int]
) -> None:
    symbols = [(symbol, 0) for symbol in sequence]
    metadata, payload = _encode_symbols(symbols, context_count=1, alphabet_size=alphabet_size)
    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    assert [decoder.decode_symbol(0) for _ in sequence] == sequence


def test_adaptive_update_and_rescale_crossing_total_4096_stays_symmetric_passes() -> None:
    alphabet_size = 5
    before_threshold = RESCALE_THRESHOLD - alphabet_size - 1
    symbols = [index % alphabet_size for index in range(before_threshold)]
    symbols.append(alphabet_size - 1)
    symbols.extend([1, 3, 1, 4, 0, 2, 2, 3, 4, 0])

    encoder = _started_encoder(context_count=2, alphabet_size=alphabet_size)
    for symbol in symbols[:before_threshold]:
        encoder.encode_symbol(symbol, 0)
    assert _adaptive_state(encoder)[1] == [RESCALE_THRESHOLD - 1, alphabet_size]

    encoder.encode_symbol(symbols[before_threshold], 0)
    encoder_totals_after_rescale = _adaptive_state(encoder)[1]
    assert encoder_totals_after_rescale[0] < RESCALE_THRESHOLD
    assert encoder_totals_after_rescale[0] == sum(_adaptive_state(encoder)[0][0])
    for symbol in symbols[before_threshold + 1 :]:
        encoder.encode_symbol(symbol, 0)

    metadata, payload = encoder.finish()
    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    decoded = [decoder.decode_symbol(0) for _ in symbols]
    assert decoded == symbols
    assert _adaptive_state(decoder) == _adaptive_state(encoder)
    assert _adaptive_state(encoder)[0][1] == [1] * alphabet_size
    assert _adaptive_state(encoder)[1][1] == alphabet_size


def test_hybrid_token_mapped_residual_stream_roundtrips_with_bypass_passes() -> None:
    residuals = [
        int(value)
        for value in build_residual_stream(shape=(27 * 20,), seed=DEFAULT_SEED, low=-255, high=255)
    ]
    mapper = HybridTokenMapper()
    contexts = [index % 27 for index in range(len(residuals))]
    encoder = _started_encoder(context_count=27, alphabet_size=mapper.alphabet_size)
    for residual, context in zip(residuals, contexts, strict=True):
        token = mapper.encode(residual)
        encoder.encode_symbol(token.token, context)
        if token.token != 0:
            encoder.encode_bypass(token.sign, 1)
            if token.token > 1:
                encoder.encode_bypass(token.mantissa, token.token - 1)
    metadata, payload = encoder.finish()

    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    decoded_residuals: list[int] = []
    for context in contexts:
        decoded_token = decoder.decode_symbol(context)
        if decoded_token == 0:
            decoded_residuals.append(mapper.decode(decoded_token, 0, 0))
            continue
        sign = decoder.decode_bypass(1)
        mantissa = decoder.decode_bypass(decoded_token - 1) if decoded_token > 1 else 0
        decoded_residuals.append(mapper.decode(decoded_token, sign, mantissa))
    assert decoded_residuals == residuals


@pytest.mark.parametrize(
    ("writes", "expected_bypass", "expected_values"),
    [
        ([(0b101, 3)], b"\xa0", [0b101]),
        (
            [(0b101, 3), (0b00011, 5), (255, 8), (1, 1)],
            b"\xa3\xff\x80",
            [0b101, 0b00011, 255, 1],
        ),
        ([(1, 1), (1, 1), (1, 1)], b"\xe0", [1, 1, 1]),
        ([(0, 0)], b"", [0]),
    ],
    ids=[
        "partial-byte-zero-padding",
        "cross-byte-boundary-msb-first",
        "single-bit-writes",
        "zero-length-bits",
    ],
)
def test_bypass_bits_roundtrip_with_msb_first_order_and_zero_padding_passes(
    writes: list[tuple[int, int]],
    expected_bypass: bytes,
    expected_values: list[int],
) -> None:
    encoder = _started_encoder(context_count=1, alphabet_size=2)
    for value, nbits in writes:
        encoder.encode_bypass(value, nbits)
    metadata, payload = encoder.finish()
    parsed = _parse_metadata(metadata)
    assert parsed["symbol_count"] == 0
    assert parsed["bypass_bit_count"] == sum(nbits for _, nbits in writes)
    assert parsed["bypass_stream_length"] == len(expected_bypass)
    range_length = cast(int, parsed["range_stream_length"])
    assert payload[range_length:] == expected_bypass

    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    assert [decoder.decode_bypass(nbits) for _, nbits in writes] == expected_values


def test_bypass_interleaving_and_decode_order_do_not_alter_symbol_state_passes() -> None:
    operations: list[tuple[str, int, int]] = [
        ("symbol", 3, 0),
        ("bypass", 0b101, 3),
        ("symbol", 1, 1),
        ("bypass", 0, 0),
        ("symbol", 7, 0),
        ("bypass", 255, 8),
        ("symbol", 0, 1),
        ("bypass", 0b10, 2),
    ]
    encoder = _started_encoder(context_count=2, alphabet_size=8)
    for kind, value, argument in operations:
        if kind == "symbol":
            encoder.encode_symbol(value, argument)
        else:
            encoder.encode_bypass(value, argument)
    metadata, payload = encoder.finish()
    parsed = _parse_metadata(metadata)
    assert parsed["symbol_count"] == 4
    assert parsed["bypass_bit_count"] == 13
    assert parsed["bypass_stream_length"] == 2
    assert cast(int, parsed["range_stream_length"]) + 2 == len(payload)

    interleaved = RangeBackend()
    interleaved.start_decoder(metadata, payload)
    interleaved_results: list[tuple[int, int]] = []
    for kind, _value, argument in operations:
        if kind == "symbol":
            interleaved_results.append((1, interleaved.decode_symbol(argument)))
        else:
            interleaved_results.append((2, interleaved.decode_bypass(argument)))

    symbols_first = RangeBackend()
    symbols_first.start_decoder(metadata, payload)
    symbol_results = [
        symbols_first.decode_symbol(argument)
        for kind, _value, argument in operations
        if kind == "symbol"
    ]
    bypass_results = [
        symbols_first.decode_bypass(argument)
        for kind, _value, argument in operations
        if kind == "bypass"
    ]
    assert interleaved_results == [
        (kind, value)
        for kind, value in (
            (1, 3),
            (2, 0b101),
            (1, 1),
            (2, 0),
            (1, 7),
            (2, 255),
            (1, 0),
            (2, 0b10),
        )
    ]
    assert symbol_results == [3, 1, 7, 0]
    assert bypass_results == [0b101, 0, 255, 0b10]
    assert (
        _adaptive_state(symbols_first) == _adaptive_state(interleaved) == _adaptive_state(encoder)
    )


def test_streaming_decoder_detects_symbol_and_bypass_overrun_fails() -> None:
    encoder = _started_encoder(context_count=2, alphabet_size=8)
    encoder.encode_symbol(1, 0)
    encoder.encode_bypass(0b101, 3)
    encoder.encode_symbol(6, 1)
    encoder.encode_bypass(0b11, 2)
    encoder.encode_symbol(0, 0)
    metadata, payload = encoder.finish()

    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    assert decoder.decode_symbol(0) == 1
    assert decoder.decode_bypass(3) == 0b101
    assert decoder.decode_symbol(1) == 6
    assert decoder.decode_bypass(2) == 0b11
    assert decoder.decode_symbol(0) == 0
    with pytest.raises(
        ValueError,
        match=re.escape("Range coder payload is overrun: expected at most 3 symbols."),
    ):
        decoder.decode_symbol(0)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Bypass stream is truncated or overrun: requested 1 bits with 0 remaining."
        ),
    ):
        decoder.decode_bypass(1)
    assert decoder.decode_bypass(0) == 0


def test_decode_rejects_truncated_and_corrupt_range_streams_fails() -> None:
    rng = make_rng(DEFAULT_SEED)
    symbols = [(int(rng.integers(0, 16)), 0) for _ in range(200)]
    metadata, payload = _encode_symbols(symbols, context_count=1, alphabet_size=16)
    parsed = _parse_metadata(metadata)
    parsed["range_stream_length"] = 5
    parsed["bypass_stream_length"] = 0
    parsed["bypass_bit_count"] = 0
    truncated = RangeBackend()
    truncated.start_decoder(canonical_json_bytes(parsed), payload[:5])
    with pytest.raises(ValueError, match="truncated or overrun"):
        _ = [truncated.decode_symbol(0) for _ in symbols]

    corrupt_metadata, corrupt_payload = _encode_symbols([(0, 0)], context_count=1, alphabet_size=2)
    corrupt = RangeBackend()
    corrupt.start_decoder(corrupt_metadata, b"\xff" * len(corrupt_payload))
    with pytest.raises(ValueError, match="corrupt or truncated"):
        corrupt.decode_symbol(0)


@pytest.mark.parametrize(
    ("context_count", "alphabet_size", "expected_error", "message"),
    [
        (0, 4, ValueError, "context_count must be positive; got 0"),
        (1, -1, ValueError, "alphabet_size must be positive; got -1"),
        (True, 4, TypeError, "context_count must be an integer; got bool"),
        (1, "4", TypeError, "alphabet_size must be an integer; got str"),
    ],
    ids=[
        "zero-context-count",
        "negative-alphabet-size",
        "bool-context-count",
        "string-alphabet-size",
    ],
)
def test_start_encoder_rejects_invalid_counts_fails(
    context_count: object,
    alphabet_size: object,
    expected_error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(expected_error, match=re.escape(message)):
        RangeBackend().start_encoder(cast(int, context_count), cast(int, alphabet_size))


@pytest.mark.parametrize(
    ("symbol", "context", "expected_error", "message"),
    [
        (-1, 0, ValueError, "Symbol must be in [0, 15]; got -1"),
        (16, 0, ValueError, "Symbol must be in [0, 15]; got 16"),
        (True, 0, TypeError, "symbol must be an integer; got bool"),
        (1.0, 0, TypeError, "symbol must be an integer; got float"),
        (1, -1, ValueError, "Context must be in [0, 3]; got -1"),
        (1, 4, ValueError, "Context must be in [0, 3]; got 4"),
        (1, True, TypeError, "context must be an integer; got bool"),
    ],
    ids=[
        "negative-symbol",
        "symbol-at-alphabet-size",
        "bool-symbol",
        "float-symbol",
        "negative-context",
        "context-at-context-count",
        "bool-context",
    ],
)
def test_encode_symbol_rejects_invalid_symbols_and_contexts_fails(
    symbol: object,
    context: object,
    expected_error: type[Exception],
    message: str,
) -> None:
    backend = _started_encoder(context_count=4, alphabet_size=16)
    with pytest.raises(expected_error, match=re.escape(message)):
        backend.encode_symbol(cast(int, symbol), cast(int, context))


@pytest.mark.parametrize(
    ("context", "expected_error", "message"),
    [
        (-1, ValueError, "Context must be in [0, 3]; got -1"),
        (4, ValueError, "Context must be in [0, 3]; got 4"),
        (True, TypeError, "context must be an integer; got bool"),
        ("0", TypeError, "context must be an integer; got str"),
    ],
    ids=["negative-context", "context-at-context-count", "bool-context", "string-context"],
)
def test_decode_symbol_rejects_invalid_context_fails(
    context: object,
    expected_error: type[Exception],
    message: str,
) -> None:
    metadata, payload = _encode_symbols([], context_count=4, alphabet_size=16)
    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    with pytest.raises(expected_error, match=re.escape(message)):
        decoder.decode_symbol(cast(int, context))


@pytest.mark.parametrize(
    ("value", "nbits", "expected_error", "message"),
    [
        (1, -1, ValueError, "nbits must be non-negative; got -1"),
        (1, True, TypeError, "nbits must be an integer; got bool"),
        (1, "3", TypeError, "nbits must be an integer; got str"),
        (True, 1, TypeError, "Bypass value must be an integer; got bool"),
        ("1", 1, TypeError, "Bypass value must be an integer; got str"),
        (8, 3, ValueError, "Bypass value must be in [0, 7] for 3 bits; got 8"),
        (-1, 3, ValueError, "Bypass value must be in [0, 7] for 3 bits; got -1"),
        (1, 0, ValueError, "Bypass value must be in [0, 0] for 0 bits; got 1"),
    ],
    ids=[
        "negative-nbits",
        "bool-nbits",
        "string-nbits",
        "bool-value",
        "string-value",
        "value-overflows-nbits",
        "negative-value",
        "nonzero-zero-width-value",
    ],
)
def test_encode_bypass_rejects_invalid_values_and_nbits_fails(
    value: object,
    nbits: object,
    expected_error: type[Exception],
    message: str,
) -> None:
    backend = _started_encoder(context_count=1, alphabet_size=2)
    with pytest.raises(expected_error, match=re.escape(message)):
        backend.encode_bypass(cast(int, value), cast(int, nbits))


@pytest.mark.parametrize(
    ("nbits", "expected_error", "message"),
    [
        (-1, ValueError, "nbits must be non-negative; got -1"),
        (True, TypeError, "nbits must be an integer; got bool"),
        ("3", TypeError, "nbits must be an integer; got str"),
    ],
    ids=["negative-nbits", "bool-nbits", "string-nbits"],
)
def test_decode_bypass_rejects_invalid_nbits_fails(
    nbits: object,
    expected_error: type[Exception],
    message: str,
) -> None:
    metadata, payload = _encode_symbols([], context_count=1, alphabet_size=2)
    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    with pytest.raises(expected_error, match=re.escape(message)):
        decoder.decode_bypass(cast(int, nbits))


def test_backend_lifecycle_misuse_fails() -> None:
    backend = RangeBackend()
    with pytest.raises(RuntimeError, match="Range encoder is not active"):
        backend.encode_symbol(0, 0)
    with pytest.raises(RuntimeError, match="Range encoder is not active"):
        backend.encode_bypass(0, 1)
    with pytest.raises(RuntimeError, match="Range encoder is not active"):
        backend.finish()
    with pytest.raises(RuntimeError, match="Range decoder is not active"):
        backend.decode_symbol(0)
    with pytest.raises(RuntimeError, match="Range decoder is not active"):
        backend.decode_bypass(1)

    encoder = _started_encoder(context_count=1, alphabet_size=4)
    encoder.encode_symbol(2, 0)
    encoder.finish()
    with pytest.raises(RuntimeError, match="Range encoder is not active"):
        encoder.encode_symbol(0, 0)
    with pytest.raises(RuntimeError, match="Range encoder is not active"):
        encoder.encode_bypass(0, 1)
    with pytest.raises(RuntimeError, match="Range encoder is not active"):
        encoder.finish()


def test_encoder_and_decoder_reuse_resets_state_deterministically_passes() -> None:
    backend = _started_encoder(context_count=2, alphabet_size=16)
    backend.encode_symbol(5, 0)
    backend.encode_bypass(3, 2)
    first = backend.finish()
    backend.start_encoder(context_count=2, alphabet_size=16)
    backend.encode_symbol(5, 0)
    backend.encode_bypass(3, 2)
    assert backend.finish() == first

    fresh = _started_encoder(context_count=2, alphabet_size=16)
    fresh.encode_symbol(5, 0)
    fresh.encode_bypass(3, 2)
    assert fresh.finish() == first

    first_metadata, first_payload = _encode_symbols([(1, 0)], context_count=1, alphabet_size=4)
    second_metadata, second_payload = _encode_symbols(
        [(3, 0), (2, 0)], context_count=1, alphabet_size=4
    )
    decoder = RangeBackend()
    decoder.start_decoder(first_metadata, first_payload)
    assert decoder.decode_symbol(0) == 1
    decoder.start_decoder(second_metadata, second_payload)
    assert [decoder.decode_symbol(0) for _ in range(2)] == [3, 2]


def test_backend_is_deterministic_integer_only_and_performs_no_io_passes(
    mocker: MockerFixture,
) -> None:
    mocker.patch("builtins.open", side_effect=AssertionError("unexpected file I/O"))
    operations: list[tuple[str, int, int]] = []
    for index in range(120):
        operations.append(("symbol", index % 9, index % 3))
        if index % 6 == 0:
            operations.append(("bypass", index % 8, 3))

    def encode_operations() -> tuple[bytes, bytes]:
        backend = _started_encoder(context_count=3, alphabet_size=9)
        for kind, value, argument in operations:
            if kind == "symbol":
                backend.encode_symbol(value, argument)
            else:
                backend.encode_bypass(value, argument)
        return backend.finish()

    metadata, payload = encode_operations()
    assert encode_operations() == (metadata, payload)
    parsed = _parse_metadata(metadata)
    numeric_keys = (
        "version",
        "context_count",
        "alphabet_size",
        "symbol_count",
        "range_stream_length",
        "bypass_stream_length",
        "bypass_bit_count",
    )
    assert all(type(parsed[key]) is int for key in numeric_keys)

    decoder = RangeBackend()
    decoder.start_decoder(metadata, payload)
    for kind, value, argument in operations:
        if kind == "symbol":
            decoded_symbol = decoder.decode_symbol(argument)
            assert type(decoded_symbol) is int
            assert decoded_symbol == value
        else:
            decoded_bypass = decoder.decode_bypass(argument)
            assert type(decoded_bypass) is int
            assert decoded_bypass == value
