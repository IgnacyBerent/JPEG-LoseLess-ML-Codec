"""Pure adaptive context-conditioned range-coder entropy backend.

Implements the pure ``EntropyBackend`` boundary of E-ADR-0004 and the adaptive
range coder of E-ADR-0001/E-ADR-0003 with deterministic integer updates under
C-ADR-0004 and strict metadata validation at the untrusted decoder edge under
C-ADR-0007. Consumes mapped non-negative symbols, context IDs and raw bypass
bits only; never reads pixels, computes contexts or maps residuals.
"""

import json
from dataclasses import dataclass
from typing import Final

from pydantic import ValidationError

from jpg_compress.contracts import RangeMetadataSchema, format_validation_error

RANGE_BACKEND_ID: Final = "range"
RANGE_MAPPER_ID: Final = "hybrid_token"
METADATA_VERSION: Final = 1
RESCALE_THRESHOLD: Final = 4096
RANGE_CODER_BITS: Final = 32

_BITS_PER_BYTE: Final = 8
_RANGE_MASK: Final = (1 << RANGE_CODER_BITS) - 1
_TOP_VALUE: Final = 1 << 24
_LOW_LIMIT: Final = 0xFF000000
_INITIAL_BYTES: Final = 5
_MODE_IDLE: Final = "idle"
_MODE_ENCODING: Final = "encoding"
_MODE_FINISHED: Final = "finished"
_MODE_DECODING: Final = "decoding"


@dataclass(frozen=True, slots=True)
class _ParsedRangeMetadata:
    context_count: int
    alphabet_size: int
    symbol_count: int
    range_stream_length: int
    bypass_stream_length: int
    bypass_bit_count: int


class RangeBackend:
    """Adaptive context-conditioned range-coder backend.

    Satisfies the pure ``EntropyBackend`` protocol with stable wire IDs
    ``range`` and ``hybrid_token``. Per-context symbol frequencies update and
    rescale identically in encoder and decoder; bypass bits live in a separate
    MSB-first stream with deterministic zero padding.
    """

    backend_id: Final = RANGE_BACKEND_ID
    mapper_id: Final = RANGE_MAPPER_ID

    def __init__(self) -> None:
        self._mode = _MODE_IDLE
        self._context_count = 0
        self._alphabet_size = 0
        self._frequencies: list[list[int]] = []
        self._totals: list[int] = []
        self._encoded_symbols = 0
        self._expected_symbols = 0
        self._decoded_symbols = 0
        self._encoder: _RangeEncoder | None = None
        self._bypass_writer: _BypassBitWriter | None = None
        self._decoder: _RangeDecoder | None = None
        self._bypass_reader: _BypassBitReader | None = None

    def start_encoder(self, context_count: int, alphabet_size: int) -> None:
        """Reset all state for a fresh encoding stream.

        Raises:
            TypeError: If ``context_count`` or ``alphabet_size`` is not an
                integer.
            ValueError: If either count is non-positive.
        """
        self._reset_contexts(
            _require_positive_int(context_count, "context_count"),
            _require_positive_int(alphabet_size, "alphabet_size"),
        )
        self._encoded_symbols = 0
        self._expected_symbols = 0
        self._decoded_symbols = 0
        self._encoder = _RangeEncoder()
        self._bypass_writer = _BypassBitWriter()
        self._decoder = None
        self._bypass_reader = None
        self._mode = _MODE_ENCODING

    def encode_symbol(self, symbol: int, context: int) -> None:
        """Encode one symbol with its context's adaptive frequency table.

        Raises:
            RuntimeError: If no encoder stream is active.
            TypeError: If ``symbol`` or ``context`` is not an integer.
            ValueError: If ``symbol`` or ``context`` lies outside the configured
                alphabet or context count.
        """
        encoder = self._encoder
        if self._mode != _MODE_ENCODING or encoder is None:
            raise RuntimeError("Range encoder is not active; call start_encoder first.")
        self._validate_symbol(symbol)
        self._validate_context(context)
        frequencies = self._frequencies[context]
        total = self._totals[context]
        cumulative = 0
        for index in range(symbol):
            cumulative += frequencies[index]
        encoder.encode(cumulative, frequencies[symbol], total)
        self._update_context(context, symbol)
        self._encoded_symbols += 1

    def encode_bypass(self, value: int, nbits: int) -> None:
        """Append ``nbits`` raw bits MSB-first to the separate bypass stream.

        Raises:
            RuntimeError: If no encoder stream is active.
            TypeError: If ``value`` or ``nbits`` is not an integer.
            ValueError: If ``nbits`` is negative or ``value`` does not fit in
                ``nbits`` bits.
        """
        writer = self._bypass_writer
        if self._mode != _MODE_ENCODING or writer is None:
            raise RuntimeError("Range encoder is not active; call start_encoder first.")
        _validate_bypass_value(value, nbits)
        writer.write_bits(value, nbits)

    def finish(self) -> tuple[bytes, bytes]:
        """Finalize both streams and return deterministic metadata and payload.

        Returns:
            ``(coder_metadata, payload)`` where payload concatenates the
            range-coded stream followed by the raw bypass stream.

        Raises:
            RuntimeError: If no encoder stream is active or it was already
                finalized.
        """
        encoder = self._encoder
        writer = self._bypass_writer
        if self._mode != _MODE_ENCODING or encoder is None or writer is None:
            raise RuntimeError("Range encoder is not active; call start_encoder first.")
        range_stream = encoder.finish()
        bypass_bit_count = writer.bit_count
        bypass_stream = writer.finish()
        metadata = _serialize_metadata(
            context_count=self._context_count,
            alphabet_size=self._alphabet_size,
            symbol_count=self._encoded_symbols,
            range_stream_length=len(range_stream),
            bypass_stream_length=len(bypass_stream),
            bypass_bit_count=bypass_bit_count,
        )
        payload = range_stream + bypass_stream
        self._encoder = None
        self._bypass_writer = None
        self._mode = _MODE_FINISHED
        return metadata, payload

    def start_decoder(self, coder_metadata: bytes, payload: bytes) -> None:
        """Reset decoder state and validate metadata plus payload framing.

        Raises:
            TypeError: If metadata or payload is not bytes.
            ValueError: If metadata is corrupt, unsupported, mismatched or its
                stream framing does not match the payload.
        """
        if not isinstance(coder_metadata, bytes):
            raise TypeError(f"coder_metadata must be bytes; got {type(coder_metadata).__name__}.")
        if not isinstance(payload, bytes):
            raise TypeError(f"payload must be bytes; got {type(payload).__name__}.")
        parsed = _parse_metadata(coder_metadata)
        range_stream, bypass_stream = _split_payload(parsed, payload)
        self._reset_contexts(parsed.context_count, parsed.alphabet_size)
        self._encoded_symbols = 0
        self._expected_symbols = parsed.symbol_count
        self._decoded_symbols = 0
        self._encoder = None
        self._bypass_writer = None
        self._decoder = _RangeDecoder(range_stream)
        self._bypass_reader = _BypassBitReader(bypass_stream, parsed.bypass_bit_count)
        self._mode = _MODE_DECODING

    def decode_symbol(self, context: int) -> int:
        """Decode the next symbol for ``context`` without reading future state.

        Returns:
            The decoded non-negative symbol value.

        Raises:
            RuntimeError: If no decoder stream is active.
            TypeError: If ``context`` is not an integer.
            ValueError: If ``context`` is out of range, the symbol stream is
                overrun, or the payload is truncated or corrupt.
        """
        decoder = self._decoder
        if self._mode != _MODE_DECODING or decoder is None:
            raise RuntimeError("Range decoder is not active; call start_decoder first.")
        self._validate_context(context)
        if self._decoded_symbols >= self._expected_symbols:
            raise ValueError(
                "Range coder payload is overrun: "
                f"expected at most {self._expected_symbols} symbols."
            )
        symbol = decoder.decode_symbol(self._frequencies[context], self._totals[context])
        self._update_context(context, symbol)
        self._decoded_symbols += 1
        return symbol

    def decode_bypass(self, nbits: int) -> int:
        """Read ``nbits`` raw bits MSB-first from the separate bypass stream.

        Returns:
            The unsigned integer assembled from the next ``nbits`` bits.

        Raises:
            RuntimeError: If no decoder stream is active.
            TypeError: If ``nbits`` is not an integer.
            ValueError: If ``nbits`` is negative or the bypass stream is
                truncated or overrun.
        """
        reader = self._bypass_reader
        if self._mode != _MODE_DECODING or reader is None:
            raise RuntimeError("Range decoder is not active; call start_decoder first.")
        if isinstance(nbits, bool) or not isinstance(nbits, int):
            raise TypeError(f"nbits must be an integer; got {type(nbits).__name__}.")
        if nbits < 0:
            raise ValueError(f"nbits must be non-negative; got {nbits}.")
        return reader.read_bits(nbits)

    def _reset_contexts(self, context_count: int, alphabet_size: int) -> None:
        self._context_count = context_count
        self._alphabet_size = alphabet_size
        self._frequencies = [[1] * alphabet_size for _ in range(context_count)]
        self._totals = [alphabet_size] * context_count

    def _validate_symbol(self, symbol: int) -> None:
        if isinstance(symbol, bool) or not isinstance(symbol, int):
            raise TypeError(f"symbol must be an integer; got {type(symbol).__name__}.")
        if not 0 <= symbol < self._alphabet_size:
            raise ValueError(f"Symbol must be in [0, {self._alphabet_size - 1}]; got {symbol}.")

    def _validate_context(self, context: int) -> None:
        if isinstance(context, bool) or not isinstance(context, int):
            raise TypeError(f"context must be an integer; got {type(context).__name__}.")
        if not 0 <= context < self._context_count:
            raise ValueError(f"Context must be in [0, {self._context_count - 1}]; got {context}.")

    def _update_context(self, context: int, symbol: int) -> None:
        frequencies = self._frequencies[context]
        frequencies[symbol] += 1
        total = self._totals[context] + 1
        if total >= RESCALE_THRESHOLD:
            # Halve each count toward its previous value while staying >= 1.
            rescaled = [max(1, (frequency + 1) // 2) for frequency in frequencies]
            self._frequencies[context] = rescaled
            total = sum(rescaled)
        self._totals[context] = total


class _RangeEncoder:
    """Carry-safe 32-bit integer range encoder using pending-byte carry handling."""

    def __init__(self) -> None:
        self._low = 0
        self._range = _RANGE_MASK
        self._cache = 0
        self._cache_size = 1
        self._output = bytearray()

    def encode(self, cumulative: int, frequency: int, total: int) -> None:
        if total <= 0 or self._range < total:
            raise ValueError("Range coder frequency total exceeds 32-bit range capacity.")
        self._range //= total
        self._low += cumulative * self._range
        self._range *= frequency
        while self._range < _TOP_VALUE:
            self._range <<= 8
            self._shift_low()

    def finish(self) -> bytes:
        for _ in range(_INITIAL_BYTES):
            self._shift_low()
        return bytes(self._output)

    def _shift_low(self) -> None:
        if self._low < _LOW_LIMIT or self._low > _RANGE_MASK:
            carry = self._low >> RANGE_CODER_BITS
            cached = self._cache
            while True:
                self._output.append((cached + carry) & 0xFF)
                cached = 0xFF
                self._cache_size -= 1
                if self._cache_size == 0:
                    break
            self._cache = (self._low >> 24) & 0xFF
        self._cache_size += 1
        self._low = (self._low << 8) & _RANGE_MASK


class _RangeDecoder:
    """Streaming decoder mirroring :class:`_RangeEncoder` interval arithmetic."""

    def __init__(self, stream: bytes) -> None:
        if len(stream) < _INITIAL_BYTES:
            raise ValueError("Range coder payload is truncated or overrun.")
        self._stream = stream
        self._byte_index = 0
        self._range = _RANGE_MASK
        self._code = 0
        for _ in range(_INITIAL_BYTES):
            # Fold five bytes into the 32-bit code; the leading byte shifts out.
            self._code = ((self._code << 8) | self._read_byte()) & _RANGE_MASK

    def decode_symbol(self, frequencies: list[int], total: int) -> int:
        if total <= 0 or self._range < total:
            raise ValueError("Range coder payload is corrupt: invalid frequency total.")
        self._range //= total
        count = self._code // self._range
        if count >= total:
            raise ValueError("Range coder payload is corrupt or truncated.")
        cumulative = 0
        symbol = -1
        for index, frequency in enumerate(frequencies):
            if count < cumulative + frequency:
                symbol = index
                break
            cumulative += frequency
        if symbol < 0:
            raise ValueError("Range coder payload is corrupt: symbol interval not found.")
        self._code -= cumulative * self._range
        self._range *= frequencies[symbol]
        while self._range < _TOP_VALUE:
            self._range <<= 8
            self._code = ((self._code << 8) | self._read_byte()) & _RANGE_MASK
        return symbol

    def _read_byte(self) -> int:
        if self._byte_index >= len(self._stream):
            raise ValueError("Range coder payload is truncated or overrun.")
        value = self._stream[self._byte_index]
        self._byte_index += 1
        return value


class _BypassBitWriter:
    """MSB-first raw bit packer with deterministic zero padding."""

    def __init__(self) -> None:
        self._output = bytearray()
        self._current = 0
        self._pending_bits = 0
        self._bit_count = 0

    @property
    def bit_count(self) -> int:
        """Return the number of meaningful bits written so far."""
        return self._bit_count

    def write_bits(self, value: int, nbits: int) -> None:
        if nbits == 0:
            return
        self._bit_count += nbits
        remaining = nbits
        while remaining:
            space = _BITS_PER_BYTE - self._pending_bits
            take = space if space < remaining else remaining
            # Shift out already-written high bits, then mask the low 'take' bits.
            chunk = (value >> (remaining - take)) & ((1 << take) - 1)
            self._current = (self._current << take) | chunk
            self._pending_bits += take
            remaining -= take
            if self._pending_bits == _BITS_PER_BYTE:
                self._output.append(self._current)
                self._current = 0
                self._pending_bits = 0

    def finish(self) -> bytes:
        if self._pending_bits > 0:
            # Left-shift the partial byte so unused low bits are zero padding.
            self._output.append(self._current << (_BITS_PER_BYTE - self._pending_bits))
            self._current = 0
            self._pending_bits = 0
        return bytes(self._output)


class _BypassBitReader:
    """MSB-first raw bit reader bounded by the metadata bypass bit count."""

    def __init__(self, payload: bytes, total_bits: int) -> None:
        self._payload = payload
        self._total_bits = total_bits
        self._bits_read = 0
        self._byte_index = 0
        self._bit_index = 0

    def read_bits(self, nbits: int) -> int:
        remaining_available = self._total_bits - self._bits_read
        if nbits > remaining_available:
            raise ValueError(
                "Bypass stream is truncated or overrun: "
                f"requested {nbits} bits with {remaining_available} remaining."
            )
        value = 0
        remaining = nbits
        while remaining:
            if self._byte_index >= len(self._payload):
                raise ValueError("Bypass stream is truncated or overrun.")
            bits_left_in_byte = _BITS_PER_BYTE - self._bit_index
            take = bits_left_in_byte if bits_left_in_byte < remaining else remaining
            shift = bits_left_in_byte - take
            chunk = (self._payload[self._byte_index] >> shift) & ((1 << take) - 1)
            value = (value << take) | chunk
            self._bit_index += take
            remaining -= take
            if self._bit_index == _BITS_PER_BYTE:
                self._bit_index = 0
                self._byte_index += 1
        self._bits_read += nbits
        return value


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be positive; got {value}.")
    return value


def _validate_bypass_value(value: int, nbits: int) -> None:
    if isinstance(nbits, bool) or not isinstance(nbits, int):
        raise TypeError(f"nbits must be an integer; got {type(nbits).__name__}.")
    if nbits < 0:
        raise ValueError(f"nbits must be non-negative; got {nbits}.")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Bypass value must be an integer; got {type(value).__name__}.")
    maximum = (1 << nbits) - 1
    if not 0 <= value <= maximum:
        raise ValueError(f"Bypass value must be in [0, {maximum}] for {nbits} bits; got {value}.")


def _serialize_metadata(
    *,
    context_count: int,
    alphabet_size: int,
    symbol_count: int,
    range_stream_length: int,
    bypass_stream_length: int,
    bypass_bit_count: int,
) -> bytes:
    metadata = {
        "version": METADATA_VERSION,
        "backend_id": RANGE_BACKEND_ID,
        "mapper_id": RANGE_MAPPER_ID,
        "context_count": context_count,
        "alphabet_size": alphabet_size,
        "symbol_count": symbol_count,
        "range_stream_length": range_stream_length,
        "bypass_stream_length": bypass_stream_length,
        "bypass_bit_count": bypass_bit_count,
    }
    return json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parse_metadata(coder_metadata: bytes) -> _ParsedRangeMetadata:
    try:
        text = coder_metadata.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid range coder metadata: not valid JSON.") from exc
    try:
        decoded = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid range coder metadata: not valid JSON.") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid range coder metadata: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
            "Invalid range coder metadata: expected a JSON object."
        )
    try:
        schema = RangeMetadataSchema.model_validate_json(text)
    except ValidationError as exc:
        raise ValueError(f"Invalid range coder metadata: {format_validation_error(exc)}") from exc
    return _ParsedRangeMetadata(
        context_count=schema.context_count,
        alphabet_size=schema.alphabet_size,
        symbol_count=schema.symbol_count,
        range_stream_length=schema.range_stream_length,
        bypass_stream_length=schema.bypass_stream_length,
        bypass_bit_count=schema.bypass_bit_count,
    )


def _split_payload(
    parsed: _ParsedRangeMetadata,
    payload: bytes,
) -> tuple[bytes, bytes]:
    if parsed.range_stream_length < _INITIAL_BYTES:
        raise ValueError(
            "Invalid range coder metadata: range_stream_length must be at least "
            f"{_INITIAL_BYTES}; got {parsed.range_stream_length}."
        )
    expected_bypass_length = (parsed.bypass_bit_count + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
    if parsed.bypass_stream_length != expected_bypass_length:
        raise ValueError(
            "Invalid range coder metadata: bypass_stream_length does not match "
            f"bypass_bit_count; got {parsed.bypass_stream_length}, "
            f"expected {expected_bypass_length}."
        )
    expected_length = parsed.range_stream_length + parsed.bypass_stream_length
    if len(payload) != expected_length:
        raise ValueError(
            "Range coder payload length mismatch: "
            f"metadata expects {expected_length} bytes; got {len(payload)}."
        )
    range_stream = payload[: parsed.range_stream_length]
    bypass_stream = payload[parsed.range_stream_length :]
    _validate_bypass_padding(bypass_stream, parsed.bypass_bit_count)
    return range_stream, bypass_stream


def _validate_bypass_padding(bypass_stream: bytes, bit_count: int) -> None:
    if bit_count == 0 or bit_count % _BITS_PER_BYTE == 0:
        return
    padding_bits = _BITS_PER_BYTE - (bit_count % _BITS_PER_BYTE)
    if bypass_stream[-1] & ((1 << padding_bits) - 1):
        raise ValueError("Invalid range coder payload: bypass stream padding bits must be zero.")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"invalid JSON constant {token}.")
