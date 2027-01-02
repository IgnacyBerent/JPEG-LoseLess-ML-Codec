import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest
from pytest_mock import MockerFixture

from jpg_compress.entropy import EntropyBackend
from jpg_compress.entropy.mappers import HYBRID_TOKEN_MAPPER_ID, HybridTokenMapper
from jpg_compress.entropy.rans import (
    MAX_ALPHABET_SIZE,
    MAX_CONTEXT_COUNT,
    METADATA_VERSION,
    PROB_BITS,
    RANS_BACKEND_ID,
    RANS_LOWER_BOUND,
    RANS_MAPPER_ID,
    RANS_STATE_BITS,
    TOTAL_FREQUENCY,
    RansBackend,
    _parse_metadata,
    _RansMetadata,
    _serialize_metadata,
    normalize_frequencies,
)
from tests.factories import (
    DEFAULT_SEED,
    build_residual_stream,
    make_rng,
)

_METADATA_HEADER_BYTES = (
    len(b"RANS") + 1 + 1 + len(RANS_BACKEND_ID) + 1 + len(RANS_MAPPER_ID) + 1 + 2 + 2 + 4 * 5
)


def _started_encoder(context_count: int = 1, alphabet_size: int = 16) -> RansBackend:
    backend = RansBackend()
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


def test_backend_ids_constants_and_metadata_roundtrip_passes() -> None:
    backend = RansBackend()
    assert isinstance(backend, EntropyBackend)
    assert RANS_BACKEND_ID == "rans"
    assert RANS_MAPPER_ID == HYBRID_TOKEN_MAPPER_ID == "hybrid_token"
    assert backend.backend_id == RANS_BACKEND_ID
    assert backend.mapper_id == RANS_MAPPER_ID
    assert (
        METADATA_VERSION,
        PROB_BITS,
        TOTAL_FREQUENCY,
        RANS_STATE_BITS,
        RANS_LOWER_BOUND,
        MAX_CONTEXT_COUNT,
        MAX_ALPHABET_SIZE,
    ) == (1, 12, 4096, 32, 1 << 23, 64, 4096)

    encoder = _started_encoder(context_count=5, alphabet_size=512)
    encoder.encode_symbol(17, 4)
    encoder.encode_bypass(0b101, 3)
    metadata, payload = encoder.finish()
    assert metadata.startswith(b"RANS\x01")
    assert len(metadata) == _METADATA_HEADER_BYTES + 2 * 5 * 512
    parsed = _parse_metadata(metadata)
    assert parsed.context_count == 5
    assert parsed.alphabet_size == 512
    assert parsed.prob_bits == PROB_BITS
    assert parsed.total_frequency == TOTAL_FREQUENCY
    assert parsed.symbol_count == 1
    assert parsed.rans_stream_length >= 4
    assert parsed.bypass_stream_length == 1
    assert parsed.bypass_bit_count == 3
    assert len(parsed.tables) == 5
    assert all(len(table) == 512 for table in parsed.tables)
    assert all(sum(table) == TOTAL_FREQUENCY for table in parsed.tables)
    assert all(min(table) >= 1 for table in parsed.tables)
    assert set(parsed.tables[0]) == {8}
    assert parsed.tables[4][17] == 3585
    assert parsed.tables[4][0] == 1
    assert parsed.tables[4][18] == 1
    assert len(payload) == parsed.rans_stream_length + parsed.bypass_stream_length
    assert payload[parsed.rans_stream_length :] == b"\xa0"

    repeat = _started_encoder(context_count=5, alphabet_size=512)
    repeat.encode_symbol(17, 4)
    repeat.encode_bypass(0b101, 3)
    assert repeat.finish() == (metadata, payload)
    decoder = RansBackend()
    decoder.start_decoder(metadata, payload)
    assert decoder.decode_symbol(4) == 17
    assert decoder.decode_bypass(3) == 0b101


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda metadata: replace(metadata, prob_bits=11),
            "Unsupported rANS probability bits 11; expected 12.",
        ),
        (
            lambda metadata: replace(metadata, context_count=0),
            "Invalid rANS coder metadata: context_count must be in [1, 64]; got 0.",
        ),
        (
            lambda metadata: replace(metadata, context_count=MAX_CONTEXT_COUNT + 1),
            "Invalid rANS coder metadata: context_count must be in [1, 64]; got 65.",
        ),
        (
            lambda metadata: replace(metadata, alphabet_size=0),
            "Invalid rANS coder metadata: alphabet_size must be in [1, 4096]; got 0.",
        ),
        (
            lambda metadata: replace(metadata, alphabet_size=MAX_ALPHABET_SIZE + 1),
            "Invalid rANS coder metadata: alphabet_size must be in [1, 4096]; got 4097.",
        ),
        (
            lambda metadata: replace(metadata, total_frequency=2048),
            "Invalid rANS coder metadata: total_frequency must equal 4096; got 2048.",
        ),
        (
            lambda metadata: replace(metadata, tables=((0, *metadata.tables[0][1:]),)),
            "Invalid rANS coder metadata: context 0 has zero frequency.",
        ),
        (
            lambda metadata: replace(
                metadata,
                tables=((*metadata.tables[0][:-1], metadata.tables[0][-1] + 1),),
            ),
            "Invalid rANS coder metadata: context 0 table sums to 4097; expected 4096.",
        ),
        (
            lambda metadata: replace(metadata, context_count=2),
            "Invalid rANS coder metadata: truncated.",
        ),
    ],
    ids=[
        "unsupported-prob-bits",
        "zero-context-count",
        "excess-context-count",
        "zero-alphabet-size",
        "excess-alphabet-size",
        "wrong-total-frequency",
        "zero-frequency",
        "table-sum-overflow",
        "context-table-truncated",
    ],
)
def test_start_decoder_rejects_invalid_metadata_fields_fails(
    mutate: Callable[[_RansMetadata], _RansMetadata], message: str
) -> None:
    valid_metadata, payload = _encode_symbols([(0, 0)], context_count=1, alphabet_size=4)
    metadata = _serialize_metadata(mutate(_parse_metadata(valid_metadata)))
    backend = RansBackend()
    with pytest.raises(ValueError, match=re.escape(message)):
        backend.start_decoder(metadata, payload)
    with pytest.raises(RuntimeError, match="rANS decoder is not active"):
        backend.decode_symbol(0)


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (b"XANS\x01", "Invalid rANS coder metadata: bad magic."),
        (b"RANS\x02", "Unsupported rANS coder metadata version: 2."),
        (b"RANS\x00", "Unsupported rANS coder metadata version: 0."),
        (b"RANS\x01\x04raws", "rANS coder metadata backend_id mismatch: 'raws'."),
        (
            b"RANS\x01\x04rans\x0chybrid_tokeX",
            "rANS coder metadata mapper_id mismatch: 'hybrid_tokeX'.",
        ),
        (
            b"RANS\x01\x04\xff\xfe\xfd\xfc",
            "Invalid rANS coder metadata: backend_id is not valid ASCII.",
        ),
    ],
    ids=[
        "bad-magic",
        "unsupported-version-2",
        "unsupported-version-0",
        "backend-id-mismatch",
        "mapper-id-mismatch",
        "non-ascii-backend-id",
    ],
)
def test_start_decoder_rejects_corrupt_metadata_header_fails(metadata: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        RansBackend().start_decoder(metadata, b"")


@pytest.mark.parametrize(
    "prefix_length",
    [0, 1, 3, 4, 5, 6, 10, 22, 23, 24, 25, 47, 48, 55],
    ids=[
        "empty",
        "one-byte",
        "partial-magic",
        "magic-only",
        "version-only",
        "partial-backend-id",
        "partial-mapper-id",
        "before-prob-bits",
        "before-context-count",
        "partial-context-count",
        "before-alphabet-size",
        "before-tables",
        "missing-tables",
        "last-table-byte",
    ],
)
def test_start_decoder_rejects_truncated_metadata_fails(prefix_length: int) -> None:
    metadata, payload = _encode_symbols([(0, 0)], context_count=1, alphabet_size=4)
    truncated = metadata[:prefix_length]
    with pytest.raises(ValueError, match=re.escape("Invalid rANS coder metadata: truncated.")):
        RansBackend().start_decoder(truncated, payload)


def test_start_decoder_rejects_trailing_and_corrupt_table_metadata_fails() -> None:
    metadata, payload = _encode_symbols([(0, 0)], context_count=1, alphabet_size=4)

    with pytest.raises(ValueError, match=re.escape("Invalid rANS coder metadata: trailing bytes.")):
        RansBackend().start_decoder(metadata + b"\x00", payload)

    corrupted_sum = metadata[:-1] + bytes([metadata[-1] + 1])
    with pytest.raises(ValueError, match="table sums to 4097; expected 4096"):
        RansBackend().start_decoder(corrupted_sum, payload)

    corrupted_zero = metadata[:-2] + b"\x00\x00"
    with pytest.raises(ValueError, match="context 0 has zero frequency"):
        RansBackend().start_decoder(corrupted_zero, payload)


def test_start_decoder_rejects_non_bytes_and_invalid_payload_framing_fails() -> None:
    metadata, payload = _encode_symbols([(1, 0)], context_count=1, alphabet_size=4)

    with pytest.raises(TypeError, match="coder_metadata must be bytes"):
        RansBackend().start_decoder(cast(bytes, "metadata"), payload)
    with pytest.raises(TypeError, match="payload must be bytes"):
        RansBackend().start_decoder(metadata, cast(bytes, bytearray(payload)))

    parsed = _parse_metadata(metadata)
    short_rans = _serialize_metadata(replace(parsed, rans_stream_length=3))
    with pytest.raises(ValueError, match="rans_stream_length must be at least 4"):
        RansBackend().start_decoder(short_rans, payload)

    mismatched_bypass = _serialize_metadata(
        replace(parsed, bypass_bit_count=3, bypass_stream_length=0)
    )
    with pytest.raises(ValueError, match="bypass_stream_length does not match bypass_bit_count"):
        RansBackend().start_decoder(mismatched_bypass, payload)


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
        RansBackend().start_decoder(metadata, altered)


def test_start_decoder_rejects_nonzero_bypass_padding_bits_fails() -> None:
    encoder = _started_encoder(context_count=1, alphabet_size=4)
    encoder.encode_symbol(1, 0)
    encoder.encode_bypass(0b101, 3)
    metadata, payload = encoder.finish()
    parsed = _parse_metadata(metadata)
    assert payload[parsed.rans_stream_length :] == b"\xa0"
    corrupted = payload[: parsed.rans_stream_length] + bytes(
        [payload[parsed.rans_stream_length] | 0x01]
    )
    with pytest.raises(ValueError, match="bypass stream padding bits must be zero"):
        RansBackend().start_decoder(metadata, corrupted)


def test_start_decoder_rejects_invalid_initial_rans_state_fails() -> None:
    metadata, _ = _encode_symbols([], context_count=1, alphabet_size=4)
    with pytest.raises(ValueError, match="invalid initial state"):
        RansBackend().start_decoder(metadata, b"\x00\x00\x00\x00")


@pytest.mark.parametrize(
    ("alphabet_size", "histogram", "expected"),
    [
        (1, [7], [4096]),
        (4, [0, 0, 0, 0], [1024, 1024, 1024, 1024]),
        (4, [10, 0, 0, 0], [4093, 1, 1, 1]),
        (3, [2, 1, 1], [2048, 1024, 1024]),
        (3, [1, 1, 1], [1366, 1365, 1365]),
        (3, [1, 1, 2], [1024, 1024, 2048]),
        (3, [0, 0, 0], [1366, 1365, 1365]),
    ],
    ids=[
        "single-symbol-alphabet",
        "zero-histogram-uniform",
        "dominant-symbol",
        "skewed-largest-remainder",
        "equal-tie-ascending-symbol",
        "skewed-tie-remainder",
        "zero-histogram-tie-ascending-symbol",
    ],
)
def test_normalize_frequencies_matches_largest_remainder_and_tie_break_passes(
    alphabet_size: int,
    histogram: list[int],
    expected: list[int],
) -> None:
    normalized = normalize_frequencies(histogram, alphabet_size)
    assert normalized == expected
    assert sum(normalized) == TOTAL_FREQUENCY
    assert all(type(value) is int for value in normalized)
    assert all(value >= 1 for value in normalized)


def test_normalize_frequencies_matches_maximum_alphabet_minimum_frequency_passes() -> None:
    normalized = normalize_frequencies([0] * MAX_ALPHABET_SIZE, MAX_ALPHABET_SIZE)
    assert len(normalized) == MAX_ALPHABET_SIZE
    assert set(normalized) == {1}
    assert sum(normalized) == TOTAL_FREQUENCY


def test_normalize_frequencies_is_deterministic_and_context_order_invariant_passes() -> None:
    histogram = [2, 1, 1]
    original = list(histogram)
    first = normalize_frequencies(histogram, 3)
    second = normalize_frequencies(histogram, 3)
    third = normalize_frequencies(tuple(histogram), 3)
    assert first == second == third == [2048, 1024, 1024]
    assert histogram == original

    first_metadata, _ = _encode_symbols(
        [(0, 0), (0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (2, 1)],
        context_count=2,
        alphabet_size=3,
    )
    swapped_metadata, _ = _encode_symbols(
        [(0, 1), (0, 1), (1, 1), (2, 1), (0, 0), (1, 0), (2, 0), (2, 0)],
        context_count=2,
        alphabet_size=3,
    )
    first_tables = _parse_metadata(first_metadata).tables
    swapped_tables = _parse_metadata(swapped_metadata).tables
    assert first_tables == ((2048, 1024, 1024), (1024, 1024, 2048))
    assert swapped_tables == (first_tables[1], first_tables[0])


@pytest.mark.parametrize(
    ("alphabet_size", "histogram", "expected_error", "message"),
    [
        (0, [1], ValueError, "alphabet_size must be positive; got 0"),
        (-1, [1], ValueError, "alphabet_size must be positive; got -1"),
        (
            MAX_ALPHABET_SIZE + 1,
            [1],
            ValueError,
            "alphabet_size must be at most 4096; got 4097",
        ),
        (True, [1], TypeError, "alphabet_size must be an integer; got bool"),
        ("4", [1], TypeError, "alphabet_size must be an integer; got str"),
        (4, [1, 2], ValueError, "histogram length must match alphabet_size: got 2, expected 4"),
        (4, [1, -1, 0, 0], ValueError, "histogram counts must be non-negative; got -1"),
        (4, [1, True, 0, 0], TypeError, "histogram counts must be integers; got bool"),
        (4, [1, "2", 0, 0], TypeError, "histogram counts must be integers; got str"),
    ],
    ids=[
        "zero-alphabet",
        "negative-alphabet",
        "excess-alphabet",
        "bool-alphabet",
        "string-alphabet",
        "histogram-length-mismatch",
        "negative-count",
        "bool-count",
        "string-count",
    ],
)
def test_normalize_frequencies_rejects_invalid_inputs_fails(
    alphabet_size: object,
    histogram: list[object],
    expected_error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(expected_error, match=re.escape(message)):
        normalize_frequencies(cast(Any, histogram), cast(Any, alphabet_size))


def test_start_encoder_accepts_moderate_context_and_alphabet_limits_passes() -> None:
    max_contexts = _started_encoder(context_count=MAX_CONTEXT_COUNT, alphabet_size=2)
    metadata, _ = max_contexts.finish()
    parsed = _parse_metadata(metadata)
    assert parsed.context_count == MAX_CONTEXT_COUNT
    assert parsed.alphabet_size == 2
    assert len(parsed.tables) == MAX_CONTEXT_COUNT
    assert len(metadata) == _METADATA_HEADER_BYTES + 2 * MAX_CONTEXT_COUNT * 2

    max_alphabet = _started_encoder(context_count=1, alphabet_size=MAX_ALPHABET_SIZE)
    alphabet_metadata, _ = max_alphabet.finish()
    alphabet_parsed = _parse_metadata(alphabet_metadata)
    assert alphabet_parsed.alphabet_size == MAX_ALPHABET_SIZE
    assert alphabet_parsed.tables == ((1,) * MAX_ALPHABET_SIZE,)
    assert len(alphabet_metadata) == _METADATA_HEADER_BYTES + 2 * MAX_ALPHABET_SIZE


@pytest.mark.parametrize(
    ("context_count", "alphabet_size", "expected_error", "message"),
    [
        (0, 4, ValueError, "context_count must be positive; got 0"),
        (1, 0, ValueError, "alphabet_size must be positive; got 0"),
        (-1, 4, ValueError, "context_count must be positive; got -1"),
        (1, -1, ValueError, "alphabet_size must be positive; got -1"),
        (
            MAX_CONTEXT_COUNT + 1,
            4,
            ValueError,
            f"context_count must be at most {MAX_CONTEXT_COUNT}; got 65",
        ),
        (
            1,
            MAX_ALPHABET_SIZE + 1,
            ValueError,
            f"alphabet_size must be at most {MAX_ALPHABET_SIZE}; got 4097",
        ),
        (True, 4, TypeError, "context_count must be an integer; got bool"),
        (1, "4", TypeError, "alphabet_size must be an integer; got str"),
    ],
    ids=[
        "zero-context-count",
        "zero-alphabet-size",
        "negative-context-count",
        "negative-alphabet-size",
        "excess-context-count",
        "excess-alphabet-size",
        "bool-context-count",
        "string-alphabet-size",
    ],
)
def test_start_encoder_rejects_invalid_counts_and_limits_fails(
    context_count: object,
    alphabet_size: object,
    expected_error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(expected_error, match=re.escape(message)):
        RansBackend().start_encoder(cast(Any, context_count), cast(Any, alphabet_size))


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
        (2, 4, []),
    ],
    ids=[
        "single-symbol-alphabet",
        "letters-at-alphabet-boundaries",
        "wide-alphabet-boundaries",
        "skewed-multi-context-zero-occurrences",
        "uniform-multi-context",
        "empty-symbol-stream",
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
    decoder = RansBackend()
    decoder.start_decoder(metadata, payload)
    decoded = [decoder.decode_symbol(context) for _, context in symbols]
    assert decoded == [symbol for symbol, _ in symbols]
    assert all(type(value) is int for value in decoded)


@pytest.mark.parametrize(
    ("seed", "context_count", "alphabet_size", "symbol_count"),
    [
        (DEFAULT_SEED, 1, 9, 5000),
        (DEFAULT_SEED + 1, 4, 17, 6000),
        (DEFAULT_SEED + 2, 27, 9, 3000),
    ],
    ids=["single-context-5000", "four-contexts-6000", "shared-causal-27-contexts-3000"],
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
    metadata, payload = _encode_symbols(
        symbols, context_count=context_count, alphabet_size=alphabet_size
    )
    decoder = RansBackend()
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
def test_renormalization_sensitive_sequences_roundtrip_passes(
    alphabet_size: int, sequence: list[int]
) -> None:
    symbols = [(symbol, 0) for symbol in sequence]
    metadata, payload = _encode_symbols(symbols, context_count=1, alphabet_size=alphabet_size)
    decoder = RansBackend()
    decoder.start_decoder(metadata, payload)
    assert [decoder.decode_symbol(0) for _ in sequence] == sequence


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
    parsed = _parse_metadata(metadata)
    assert parsed.context_count == 27
    assert parsed.alphabet_size == mapper.alphabet_size

    decoder = RansBackend()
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
        ([(0b101101, 6), (0b11, 2), (0, 0)], b"\xb7", [0b101101, 0b11, 0]),
    ],
    ids=[
        "partial-byte-zero-padding",
        "cross-byte-boundary-msb-first",
        "single-bit-writes",
        "zero-length-bits",
        "six-and-two-bit-writes",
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
    assert parsed.symbol_count == 0
    assert parsed.bypass_bit_count == sum(nbits for _, nbits in writes)
    assert parsed.bypass_stream_length == len(expected_bypass)
    assert payload[parsed.rans_stream_length :] == expected_bypass
    assert parsed.rans_stream_length + len(expected_bypass) == len(payload)

    decoder = RansBackend()
    decoder.start_decoder(metadata, payload)
    decoded = [decoder.decode_bypass(nbits) for _, nbits in writes]
    assert decoded == expected_values
    assert all(type(value) is int for value in decoded)


@pytest.mark.parametrize(
    ("value", "nbits"),
    [
        (0, 0),
        (0, 1),
        (1, 1),
        (0, 7),
        (127, 7),
        ((1 << 17) - 1, 17),
        (0, 17),
        (0xABCD, 16),
        (0x12345678, 32),
    ],
    ids=[
        "zero-zero-bits",
        "zero-one-bit",
        "one-one-bit",
        "zero-seven-bits",
        "max-seven-bits",
        "max-seventeen-bits",
        "zero-seventeen-bits",
        "sixteen-bit-pattern",
        "thirty-two-bit-pattern",
    ],
)
def test_bypass_arbitrary_values_and_nbits_roundtrip_passes(value: int, nbits: int) -> None:
    encoder = _started_encoder(context_count=1, alphabet_size=2)
    encoder.encode_bypass(value, nbits)
    metadata, payload = encoder.finish()
    parsed = _parse_metadata(metadata)
    assert parsed.bypass_bit_count == nbits
    assert parsed.bypass_stream_length == (nbits + 7) // 8
    assert parsed.rans_stream_length + parsed.bypass_stream_length == len(payload)

    decoder = RansBackend()
    decoder.start_decoder(metadata, payload)
    decoded = decoder.decode_bypass(nbits)
    assert decoded == value
    assert type(decoded) is int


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
    assert parsed.symbol_count == 4
    assert parsed.bypass_bit_count == 13
    assert parsed.bypass_stream_length == 2
    assert parsed.rans_stream_length + 2 == len(payload)

    symbols_only = _started_encoder(context_count=2, alphabet_size=8)
    for kind, value, argument in operations:
        if kind == "symbol":
            symbols_only.encode_symbol(value, argument)
    symbols_metadata, symbols_payload = symbols_only.finish()
    symbols_parsed = _parse_metadata(symbols_metadata)
    assert symbols_parsed.tables == parsed.tables
    assert symbols_parsed.symbol_count == parsed.symbol_count
    assert symbols_parsed.rans_stream_length == parsed.rans_stream_length
    assert symbols_parsed.bypass_bit_count == 0
    assert symbols_parsed.bypass_stream_length == 0
    assert symbols_payload == payload[: parsed.rans_stream_length]

    interleaved = RansBackend()
    interleaved.start_decoder(metadata, payload)
    interleaved_results: list[tuple[int, int]] = []
    for kind, _value, argument in operations:
        if kind == "symbol":
            interleaved_results.append((1, interleaved.decode_symbol(argument)))
        else:
            interleaved_results.append((2, interleaved.decode_bypass(argument)))
    assert interleaved_results == [
        (1, 3),
        (2, 0b101),
        (1, 1),
        (2, 0),
        (1, 7),
        (2, 255),
        (1, 0),
        (2, 0b10),
    ]

    symbols_first = RansBackend()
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
    assert symbol_results == [3, 1, 7, 0]
    assert bypass_results == [0b101, 0, 255, 0b10]


def test_streaming_decoder_detects_symbol_and_bypass_overrun_fails() -> None:
    encoder = _started_encoder(context_count=2, alphabet_size=8)
    encoder.encode_symbol(1, 0)
    encoder.encode_bypass(0b101, 3)
    encoder.encode_symbol(6, 1)
    encoder.encode_bypass(0b11, 2)
    encoder.encode_symbol(0, 0)
    metadata, payload = encoder.finish()

    decoder = RansBackend()
    decoder.start_decoder(metadata, payload)
    assert decoder.decode_symbol(0) == 1
    assert decoder.decode_bypass(3) == 0b101
    assert decoder.decode_symbol(1) == 6
    assert decoder.decode_bypass(2) == 0b11
    assert decoder.decode_symbol(0) == 0
    with pytest.raises(
        ValueError,
        match=re.escape("rANS coder payload is overrun: expected at most 3 symbols."),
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


def test_decode_rejects_truncated_rans_stream_fails() -> None:
    rng = make_rng(DEFAULT_SEED)
    symbols = [(int(rng.integers(0, 16)), 0) for _ in range(200)]
    metadata, payload = _encode_symbols(symbols, context_count=1, alphabet_size=16)
    parsed = _parse_metadata(metadata)
    truncated_metadata = _serialize_metadata(replace(parsed, rans_stream_length=4))
    decoder = RansBackend()
    decoder.start_decoder(truncated_metadata, payload[:4])
    with pytest.raises(ValueError, match="truncated or overrun"):
        _ = [decoder.decode_symbol(0) for _ in symbols]


def test_metadata_includes_compact_table_bytes_passes() -> None:
    metadata, payload = _encode_symbols([(0, 0)], context_count=1, alphabet_size=2)
    parsed = _parse_metadata(metadata)
    assert metadata[:4] == b"RANS"
    assert metadata.endswith(b"\x0f\xff\x00\x01")
    assert len(metadata) == _METADATA_HEADER_BYTES + 2 * 1 * 2 == 52
    assert parsed.tables == ((4095, 1),)
    assert len(payload) == parsed.rans_stream_length == 4

    larger_metadata, _ = _encode_symbols([], context_count=2, alphabet_size=4)
    assert len(larger_metadata) == _METADATA_HEADER_BYTES + 2 * 2 * 4 == 64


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
        backend.encode_symbol(cast(Any, symbol), cast(Any, context))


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
    decoder = RansBackend()
    decoder.start_decoder(metadata, payload)
    with pytest.raises(expected_error, match=re.escape(message)):
        decoder.decode_symbol(cast(Any, context))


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
        backend.encode_bypass(cast(Any, value), cast(Any, nbits))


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
    decoder = RansBackend()
    decoder.start_decoder(metadata, payload)
    with pytest.raises(expected_error, match=re.escape(message)):
        decoder.decode_bypass(cast(Any, nbits))


def test_backend_lifecycle_misuse_fails() -> None:
    backend = RansBackend()
    with pytest.raises(RuntimeError, match="rANS encoder is not active"):
        backend.encode_symbol(0, 0)
    with pytest.raises(RuntimeError, match="rANS encoder is not active"):
        backend.encode_bypass(0, 1)
    with pytest.raises(RuntimeError, match="rANS encoder is not active"):
        backend.finish()
    with pytest.raises(RuntimeError, match="rANS decoder is not active"):
        backend.decode_symbol(0)
    with pytest.raises(RuntimeError, match="rANS decoder is not active"):
        backend.decode_bypass(1)

    encoder = _started_encoder(context_count=1, alphabet_size=4)
    encoder.encode_symbol(2, 0)
    encoder.finish()
    with pytest.raises(RuntimeError, match="rANS encoder is not active"):
        encoder.encode_symbol(0, 0)
    with pytest.raises(RuntimeError, match="rANS encoder is not active"):
        encoder.encode_bypass(0, 1)
    with pytest.raises(RuntimeError, match="rANS encoder is not active"):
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
    decoder = RansBackend()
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
    numeric_fields = (
        parsed.context_count,
        parsed.alphabet_size,
        parsed.prob_bits,
        parsed.total_frequency,
        parsed.symbol_count,
        parsed.rans_stream_length,
        parsed.bypass_stream_length,
        parsed.bypass_bit_count,
    )
    assert all(type(value) is int for value in numeric_fields)
    assert all(type(value) is int for table in parsed.tables for value in table)

    decoder = RansBackend()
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
