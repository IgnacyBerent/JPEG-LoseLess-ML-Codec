"""Pure static context-conditioned rANS entropy backend.

Implements the pure ``EntropyBackend`` boundary of E-ADR-0004 and the static
context-conditioned rANS coder of E-ADR-0001/E-ADR-0002 with deterministic
integer-only table normalization, compact binary tables and separate bypass
bits under C-ADR-0004/C-ADR-0005 and strict decoder metadata validation at the
untrusted edge under C-ADR-0007. Consumes mapped non-negative symbols, context
IDs and raw bypass bits only; never reads pixels, computes contexts or maps
residuals.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

RANS_BACKEND_ID: Final = "rans"
RANS_MAPPER_ID: Final = "hybrid_token"
METADATA_VERSION: Final = 1
PROB_BITS: Final = 12
TOTAL_FREQUENCY: Final = 1 << PROB_BITS
RANS_STATE_BITS: Final = 32
# Byte-wise renormalization keeps the 32-bit state in [2**23, 2**31) for 12-bit
# probability tables: x_max = ((RANS_LOWER_BOUND >> PROB_BITS) << 8) * freq.
RANS_LOWER_BOUND: Final = 1 << 23
MAX_CONTEXT_COUNT: Final = 64
MAX_ALPHABET_SIZE: Final = TOTAL_FREQUENCY

_BITS_PER_BYTE: Final = 8
_MAX_ID_LENGTH: Final = 255
_BYTES_PER_STATE: Final = RANS_STATE_BITS // _BITS_PER_BYTE
_STATE_MASK: Final = (1 << RANS_STATE_BITS) - 1
_PROB_MASK: Final = TOTAL_FREQUENCY - 1
_METADATA_MAGIC: Final = b"RANS"
_MODE_IDLE: Final = "idle"
_MODE_ENCODING: Final = "encoding"
_MODE_FINISHED: Final = "finished"
_MODE_DECODING: Final = "decoding"


@dataclass(frozen=True, slots=True)
class _RansMetadata:
    context_count: int
    alphabet_size: int
    prob_bits: int
    total_frequency: int
    symbol_count: int
    rans_stream_length: int
    bypass_stream_length: int
    bypass_bit_count: int
    tables: tuple[tuple[int, ...], ...]


class RansBackend:
    """Static context-conditioned rANS backend.

    Satisfies the pure ``EntropyBackend`` protocol with stable wire IDs
    ``rans`` and ``hybrid_token``. The encoder buffers symbols to build static
    per-context tables, encodes them in reverse order, and frames the rANS
    stream followed by a separate MSB-first bypass stream. The decoder streams
    symbols forward using the serialized static tables.
    """

    backend_id: Final = RANS_BACKEND_ID
    mapper_id: Final = RANS_MAPPER_ID

    def __init__(self) -> None:
        self._mode = _MODE_IDLE
        self._context_count = 0
        self._alphabet_size = 0
        self._histograms: list[list[int]] = []
        self._symbols: list[tuple[int, int]] = []
        self._tables: list[list[int]] = []
        self._cumulative_tables: list[list[int]] = []
        self._decode_tables: list[list[int]] = []
        self._expected_symbols = 0
        self._decoded_symbols = 0
        self._encoder: _RansEncoder | None = None
        self._bypass_writer: _BypassBitWriter | None = None
        self._decoder: _RansDecoder | None = None
        self._bypass_reader: _BypassBitReader | None = None

    def start_encoder(self, context_count: int, alphabet_size: int) -> None:
        """Reset all state for a fresh encoding stream.

        Raises:
            TypeError: If ``context_count`` or ``alphabet_size`` is not an
                integer.
            ValueError: If either count is non-positive, ``context_count``
                exceeds ``MAX_CONTEXT_COUNT`` or ``alphabet_size`` exceeds the
                power-of-two frequency total.
        """
        validated_contexts = _require_positive_int(context_count, "context_count")
        validated_alphabet = _require_positive_int(alphabet_size, "alphabet_size")
        if validated_contexts > MAX_CONTEXT_COUNT:
            raise ValueError(
                f"context_count must be at most {MAX_CONTEXT_COUNT}; got {validated_contexts}."
            )
        if validated_alphabet > MAX_ALPHABET_SIZE:
            raise ValueError(
                f"alphabet_size must be at most {MAX_ALPHABET_SIZE}; got {validated_alphabet}."
            )
        self._context_count = validated_contexts
        self._alphabet_size = validated_alphabet
        self._histograms = [[0] * validated_alphabet for _ in range(validated_contexts)]
        self._symbols = []
        self._tables = []
        self._cumulative_tables = []
        self._decode_tables = []
        self._expected_symbols = 0
        self._decoded_symbols = 0
        self._encoder = _RansEncoder()
        self._bypass_writer = _BypassBitWriter()
        self._decoder = None
        self._bypass_reader = None
        self._mode = _MODE_ENCODING

    def encode_symbol(self, symbol: int, context: int) -> None:
        """Buffer one symbol and update its context histogram.

        Symbols are coded in reverse order by :meth:`finish` after the static
        per-context tables are normalized.

        Raises:
            RuntimeError: If no encoder stream is active.
            TypeError: If ``symbol`` or ``context`` is not an integer.
            ValueError: If ``symbol`` or ``context`` lies outside the configured
                alphabet or context count.
        """
        if self._mode != _MODE_ENCODING or self._encoder is None:
            raise RuntimeError("rANS encoder is not active; call start_encoder first.")
        self._validate_symbol(symbol)
        self._validate_context(context)
        self._histograms[context][symbol] += 1
        self._symbols.append((symbol, context))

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
            raise RuntimeError("rANS encoder is not active; call start_encoder first.")
        _validate_bypass_value(value, nbits)
        writer.write_bits(value, nbits)

    def finish(self) -> tuple[bytes, bytes]:
        """Normalize tables, encode buffered symbols in reverse and frame output.

        Returns:
            ``(coder_metadata, payload)`` where metadata contains the compact
            binary tables and payload concatenates the rANS stream followed by
            the raw bypass stream.

        Raises:
            RuntimeError: If no encoder stream is active or it was already
                finalized.
        """
        encoder = self._encoder
        writer = self._bypass_writer
        if self._mode != _MODE_ENCODING or encoder is None or writer is None:
            raise RuntimeError("rANS encoder is not active; call start_encoder first.")
        tables = [
            normalize_frequencies(histogram, self._alphabet_size) for histogram in self._histograms
        ]
        cumulative_tables = [_cumulative_table(table) for table in tables]
        for symbol, context in reversed(self._symbols):
            frequency = tables[context][symbol]
            cumulative = cumulative_tables[context][symbol]
            encoder.encode(cumulative, frequency)
        rans_stream = encoder.finish()
        bypass_bit_count = writer.bit_count
        bypass_stream = writer.finish()
        metadata = _RansMetadata(
            context_count=self._context_count,
            alphabet_size=self._alphabet_size,
            prob_bits=PROB_BITS,
            total_frequency=TOTAL_FREQUENCY,
            symbol_count=len(self._symbols),
            rans_stream_length=len(rans_stream),
            bypass_stream_length=len(bypass_stream),
            bypass_bit_count=bypass_bit_count,
            tables=tuple(tuple(table) for table in tables),
        )
        self._tables = tables
        self._cumulative_tables = cumulative_tables
        self._encoder = None
        self._bypass_writer = None
        self._mode = _MODE_FINISHED
        return _serialize_metadata(metadata), rans_stream + bypass_stream

    def start_decoder(self, coder_metadata: bytes, payload: bytes) -> None:
        """Reset decoder state and validate metadata plus payload framing.

        Raises:
            TypeError: If metadata or payload is not bytes.
            ValueError: If metadata is corrupt, unsupported, mismatched or its
                tables/framing are invalid.
        """
        if not isinstance(coder_metadata, bytes):
            raise TypeError(f"coder_metadata must be bytes; got {type(coder_metadata).__name__}.")
        if not isinstance(payload, bytes):
            raise TypeError(f"payload must be bytes; got {type(payload).__name__}.")
        parsed = _parse_metadata(coder_metadata)
        rans_stream, bypass_stream = _split_payload(parsed, payload)
        self._context_count = parsed.context_count
        self._alphabet_size = parsed.alphabet_size
        tables = [list(table) for table in parsed.tables]
        self._tables = tables
        self._cumulative_tables = [_cumulative_table(table) for table in tables]
        self._decode_tables = [_decode_table(table) for table in tables]
        self._histograms = []
        self._symbols = []
        self._expected_symbols = parsed.symbol_count
        self._decoded_symbols = 0
        self._encoder = None
        self._bypass_writer = None
        self._decoder = _RansDecoder(rans_stream)
        self._bypass_reader = _BypassBitReader(bypass_stream, parsed.bypass_bit_count)
        self._mode = _MODE_DECODING

    def decode_symbol(self, context: int) -> int:
        """Decode the next static-table symbol for ``context``.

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
            raise RuntimeError("rANS decoder is not active; call start_decoder first.")
        self._validate_context(context)
        if self._decoded_symbols >= self._expected_symbols:
            raise ValueError(
                f"rANS coder payload is overrun: expected at most {self._expected_symbols} symbols."
            )
        symbol = decoder.decode_symbol(
            self._tables[context],
            self._cumulative_tables[context],
            self._decode_tables[context],
        )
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
            raise RuntimeError("rANS decoder is not active; call start_decoder first.")
        if isinstance(nbits, bool) or not isinstance(nbits, int):
            raise TypeError(f"nbits must be an integer; got {type(nbits).__name__}.")
        if nbits < 0:
            raise ValueError(f"nbits must be non-negative; got {nbits}.")
        return reader.read_bits(nbits)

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


def normalize_frequencies(histogram: Sequence[int], alphabet_size: int) -> list[int]:
    """Normalize a histogram to the power-of-two total with minimum frequency one.

    Every symbol reserves frequency one; the remaining total frequency is
    distributed proportionally by integer largest remainder, breaking ties by
    ascending symbol index. A context with no observed symbols distributes the
    remaining frequency uniformly instead.

    Raises:
        TypeError: If ``alphabet_size`` or a histogram count is not an integer.
        ValueError: If ``alphabet_size`` is outside
            ``[1, MAX_ALPHABET_SIZE]``, the histogram length differs from
            ``alphabet_size``, or a count is negative.
    """
    validated_alphabet = _require_positive_int(alphabet_size, "alphabet_size")
    if validated_alphabet > MAX_ALPHABET_SIZE:
        raise ValueError(
            f"alphabet_size must be at most {MAX_ALPHABET_SIZE}; got {validated_alphabet}."
        )
    if len(histogram) != validated_alphabet:
        raise ValueError(
            "histogram length must match alphabet_size: "
            f"got {len(histogram)}, expected {validated_alphabet}."
        )
    counts: list[int] = []
    for count in histogram:
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"histogram counts must be integers; got {type(count).__name__}.")
        if count < 0:
            raise ValueError(f"histogram counts must be non-negative; got {count}.")
        counts.append(count)
    remaining = TOTAL_FREQUENCY - validated_alphabet
    observed = sum(counts)
    weights = counts if observed > 0 else [1] * validated_alphabet
    denominator = observed if observed > 0 else validated_alphabet
    extras = [0] * validated_alphabet
    remainders = [0] * validated_alphabet
    allocated = 0
    for index, weight in enumerate(weights):
        numerator = weight * remaining
        share = numerator // denominator
        extras[index] = share
        remainders[index] = numerator % denominator
        allocated += share
    leftover = remaining - allocated
    if leftover:
        order = sorted(range(validated_alphabet), key=lambda index: (-remainders[index], index))
        for index in order[:leftover]:
            extras[index] += 1
    return [1 + extra for extra in extras]


class _RansEncoder:
    """Byte-renormalized 32-bit rANS encoder emitting symbols in reverse order."""

    def __init__(self) -> None:
        self._state = RANS_LOWER_BOUND
        self._emitted = bytearray()

    def encode(self, cumulative: int, frequency: int) -> None:
        state = self._state
        x_max = ((RANS_LOWER_BOUND >> PROB_BITS) << _BITS_PER_BYTE) * frequency
        while state >= x_max:
            # Emit the low byte and shift right by one byte, scaling down by 256.
            self._emitted.append(state & 0xFF)
            state >>= _BITS_PER_BYTE
        # Fold the symbol interval into the state integer without division loss.
        self._state = ((state // frequency) << PROB_BITS) + (state % frequency) + cumulative

    def finish(self) -> bytes:
        # Emitted bytes were collected in reverse decode order; flush state first.
        self._emitted.reverse()
        return self._state.to_bytes(_BYTES_PER_STATE, "little") + bytes(self._emitted)


class _RansDecoder:
    """Streaming forward rANS decoder mirroring :class:`_RansEncoder`."""

    def __init__(self, stream: bytes) -> None:
        if len(stream) < _BYTES_PER_STATE:
            raise ValueError("rANS coder payload is truncated or overrun.")
        state = int.from_bytes(stream[:_BYTES_PER_STATE], "little")
        if state < RANS_LOWER_BOUND or state > _STATE_MASK:
            raise ValueError("rANS coder payload is corrupt: invalid initial state.")
        self._stream = stream
        self._byte_index = _BYTES_PER_STATE
        self._state = state

    def decode_symbol(
        self,
        frequencies: list[int],
        cumulative_frequencies: list[int],
        decode_table: list[int],
    ) -> int:
        state = self._state
        slot = state & _PROB_MASK
        symbol = decode_table[slot]
        frequency = frequencies[symbol]
        cumulative = cumulative_frequencies[symbol]
        # Invert the encoder's interval fold, then restore the lower bound by bytes.
        state = frequency * (state >> PROB_BITS) + slot - cumulative
        while state < RANS_LOWER_BOUND:
            if self._byte_index >= len(self._stream):
                raise ValueError("rANS coder payload is truncated or overrun.")
            state = (state << _BITS_PER_BYTE) | self._stream[self._byte_index]
            self._byte_index += 1
        self._state = state
        return symbol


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


class _BinaryReader:
    """Big-endian cursor over untrusted binary backend metadata."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._offset = 0

    @property
    def remaining(self) -> int:
        """Return the number of unread metadata bytes."""
        return len(self._data) - self._offset

    def read_u8(self) -> int:
        return int.from_bytes(self._take(1), "big")

    def read_u16(self) -> int:
        return int.from_bytes(self._take(2), "big")

    def read_u32(self) -> int:
        return int.from_bytes(self._take(4), "big")

    def read_raw(self, length: int) -> bytes:
        return self._take(length)

    def read_id(self, name: str) -> str:
        length = self.read_u8()
        raw = self._take(length)
        try:
            return raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid rANS coder metadata: {name} is not valid ASCII.") from exc

    def _take(self, length: int) -> bytes:
        if self._offset + length > len(self._data):
            raise ValueError("Invalid rANS coder metadata: truncated.")
        chunk = self._data[self._offset : self._offset + length]
        self._offset += length
        return chunk


def _cumulative_table(frequencies: list[int]) -> list[int]:
    cumulative: list[int] = []
    total = 0
    for frequency in frequencies:
        cumulative.append(total)
        total += frequency
    return cumulative


def _decode_table(frequencies: list[int]) -> list[int]:
    table = [0] * TOTAL_FREQUENCY
    start = 0
    for symbol, frequency in enumerate(frequencies):
        end = start + frequency
        table[start:end] = [symbol] * frequency
        start = end
    return table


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


def _serialize_metadata(metadata: _RansMetadata) -> bytes:
    output = bytearray(_METADATA_MAGIC)
    output.append(METADATA_VERSION)
    _append_id(output, RANS_BACKEND_ID)
    _append_id(output, RANS_MAPPER_ID)
    output.append(metadata.prob_bits)
    _append_u16(output, metadata.context_count)
    _append_u16(output, metadata.alphabet_size)
    _append_u32(output, metadata.total_frequency)
    _append_u32(output, metadata.symbol_count)
    _append_u32(output, metadata.rans_stream_length)
    _append_u32(output, metadata.bypass_stream_length)
    _append_u32(output, metadata.bypass_bit_count)
    for table in metadata.tables:
        for frequency in table:
            _append_u16(output, frequency)
    return bytes(output)


def _append_id(output: bytearray, value: str) -> None:
    encoded = value.encode("ascii")
    if len(encoded) > _MAX_ID_LENGTH:
        raise ValueError(f"Identifier is too long to serialize: {value!r}.")
    output.append(len(encoded))
    output.extend(encoded)


def _append_u16(output: bytearray, value: int) -> None:
    output.extend(value.to_bytes(2, "big"))


def _append_u32(output: bytearray, value: int) -> None:
    output.extend(value.to_bytes(4, "big"))


def _parse_metadata(coder_metadata: bytes) -> _RansMetadata:
    reader = _BinaryReader(coder_metadata)
    magic = reader.read_raw(len(_METADATA_MAGIC))
    if magic != _METADATA_MAGIC:
        raise ValueError("Invalid rANS coder metadata: bad magic.")
    version = reader.read_u8()
    if version != METADATA_VERSION:
        raise ValueError(f"Unsupported rANS coder metadata version: {version}.")
    backend_id = reader.read_id("backend_id")
    if backend_id != RANS_BACKEND_ID:
        raise ValueError(f"rANS coder metadata backend_id mismatch: {backend_id!r}.")
    mapper_id = reader.read_id("mapper_id")
    if mapper_id != RANS_MAPPER_ID:
        raise ValueError(f"rANS coder metadata mapper_id mismatch: {mapper_id!r}.")
    prob_bits = reader.read_u8()
    if prob_bits != PROB_BITS:
        raise ValueError(f"Unsupported rANS probability bits {prob_bits}; expected {PROB_BITS}.")
    context_count = reader.read_u16()
    if not 1 <= context_count <= MAX_CONTEXT_COUNT:
        raise ValueError(
            "Invalid rANS coder metadata: context_count must be in "
            f"[1, {MAX_CONTEXT_COUNT}]; got {context_count}."
        )
    alphabet_size = reader.read_u16()
    if not 1 <= alphabet_size <= MAX_ALPHABET_SIZE:
        raise ValueError(
            "Invalid rANS coder metadata: alphabet_size must be in "
            f"[1, {MAX_ALPHABET_SIZE}]; got {alphabet_size}."
        )
    total_frequency = reader.read_u32()
    if total_frequency != TOTAL_FREQUENCY:
        raise ValueError(
            "Invalid rANS coder metadata: total_frequency must equal "
            f"{TOTAL_FREQUENCY}; got {total_frequency}."
        )
    symbol_count = reader.read_u32()
    rans_stream_length = reader.read_u32()
    bypass_stream_length = reader.read_u32()
    bypass_bit_count = reader.read_u32()
    tables = _parse_tables(
        reader,
        context_count=context_count,
        alphabet_size=alphabet_size,
        total_frequency=total_frequency,
    )
    if reader.remaining != 0:
        raise ValueError("Invalid rANS coder metadata: trailing bytes.")
    return _RansMetadata(
        context_count=context_count,
        alphabet_size=alphabet_size,
        prob_bits=prob_bits,
        total_frequency=total_frequency,
        symbol_count=symbol_count,
        rans_stream_length=rans_stream_length,
        bypass_stream_length=bypass_stream_length,
        bypass_bit_count=bypass_bit_count,
        tables=tables,
    )


def _parse_tables(
    reader: _BinaryReader,
    *,
    context_count: int,
    alphabet_size: int,
    total_frequency: int,
) -> tuple[tuple[int, ...], ...]:
    tables: list[tuple[int, ...]] = []
    for context in range(context_count):
        frequencies: list[int] = []
        table_sum = 0
        for _ in range(alphabet_size):
            frequency = reader.read_u16()
            if frequency < 1:
                raise ValueError(
                    f"Invalid rANS coder metadata: context {context} has zero frequency."
                )
            frequencies.append(frequency)
            table_sum += frequency
        if table_sum != total_frequency:
            raise ValueError(
                f"Invalid rANS coder metadata: context {context} table sums to "
                f"{table_sum}; expected {total_frequency}."
            )
        tables.append(tuple(frequencies))
    return tuple(tables)


def _split_payload(parsed: _RansMetadata, payload: bytes) -> tuple[bytes, bytes]:
    if parsed.rans_stream_length < _BYTES_PER_STATE:
        raise ValueError(
            "Invalid rANS coder metadata: rans_stream_length must be at least "
            f"{_BYTES_PER_STATE}; got {parsed.rans_stream_length}."
        )
    expected_bypass_length = (parsed.bypass_bit_count + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
    if parsed.bypass_stream_length != expected_bypass_length:
        raise ValueError(
            "Invalid rANS coder metadata: bypass_stream_length does not match "
            f"bypass_bit_count; got {parsed.bypass_stream_length}, "
            f"expected {expected_bypass_length}."
        )
    expected_length = parsed.rans_stream_length + parsed.bypass_stream_length
    if len(payload) != expected_length:
        raise ValueError(
            "rANS coder payload length mismatch: "
            f"metadata expects {expected_length} bytes; got {len(payload)}."
        )
    rans_stream = payload[: parsed.rans_stream_length]
    bypass_stream = payload[parsed.rans_stream_length :]
    _validate_bypass_padding(bypass_stream, parsed.bypass_bit_count)
    return rans_stream, bypass_stream


def _validate_bypass_padding(bypass_stream: bytes, bit_count: int) -> None:
    if bit_count == 0 or bit_count % _BITS_PER_BYTE == 0:
        return
    padding_bits = _BITS_PER_BYTE - (bit_count % _BITS_PER_BYTE)
    if bypass_stream[-1] & ((1 << padding_bits) - 1):
        raise ValueError("Invalid rANS coder payload: bypass stream padding bits must be zero.")
