"""Pure adaptive context-conditioned Golomb-Rice entropy backend.

Implements the pure ``EntropyBackend`` boundary of E-ADR-0004 and the adaptive
Golomb-Rice baseline of E-ADR-0001/E-ADR-0005. Consumes mapped non-negative
symbols and context IDs only; never reads pixels, computes contexts or maps
residuals.
"""

import json
from numbers import Integral
from typing import Final

from pydantic import ValidationError

from jpg_compress.contracts import GolombRiceMetadataSchema, format_validation_error

GOLOMB_RICE_BACKEND_ID: Final = "golomb_rice"
GOLOMB_RICE_MAPPER_ID: Final = "zigzag"
METADATA_VERSION: Final = 1
MAX_K: Final = 12
RESCALE_THRESHOLD: Final = 64

_BITS_PER_BYTE: Final = 8
_MODE_IDLE: Final = "idle"
_MODE_ENCODING: Final = "encoding"
_MODE_FINISHED: Final = "finished"
_MODE_DECODING: Final = "decoding"


class GolombRiceBackend:
    """Adaptive context-conditioned Golomb-Rice backend.

    Satisfies the pure ``EntropyBackend`` protocol with stable wire IDs
    ``golomb_rice`` and ``zigzag``; there is no bypass stream.
    """

    backend_id: Final = GOLOMB_RICE_BACKEND_ID
    mapper_id: Final = GOLOMB_RICE_MAPPER_ID

    def __init__(self) -> None:
        self._mode = _MODE_IDLE
        self._context_count = 0
        self._alphabet_size = 0
        self._a: list[int] = []
        self._n: list[int] = []
        self._writer: _BitWriter | None = None
        self._reader: _BitReader | None = None

    def start_encoder(self, context_count: int, alphabet_size: int) -> None:
        """Reset all state for a fresh encoding stream.

        Raises:
            TypeError: If a count is not an integer or is a boolean.
            ValueError: If a count is not positive.
        """
        context_total = _require_positive_integer(context_count, "context_count")
        symbol_total = _require_positive_integer(alphabet_size, "alphabet_size")
        self._reset_contexts(context_total, symbol_total)
        self._writer = _BitWriter()
        self._reader = None
        self._mode = _MODE_ENCODING

    def encode_symbol(self, symbol: int, context: int) -> None:
        """Encode one mapped symbol with the context's adaptive ``k``.

        Raises:
            RuntimeError: If no encoder stream is active.
            TypeError: If ``symbol`` or ``context`` is not an integer or is a
                boolean.
            ValueError: If ``symbol`` or ``context`` is out of range.
        """
        writer = self._writer
        if self._mode != _MODE_ENCODING or writer is None:
            raise RuntimeError("Golomb-Rice encoder is not active; call start_encoder first.")
        context_id = self._validate_context(context)
        symbol_value = _require_integer(symbol, "symbol")
        if not 0 <= symbol_value < self._alphabet_size:
            raise ValueError(
                f"Symbol must be in [0, {self._alphabet_size - 1}]; got {symbol_value}."
            )
        self.encode_symbol_trusted(symbol_value, context_id)

    def encode_symbol_trusted(self, symbol: int, context: int) -> None:
        """Encode a codec-validated mapped symbol with the context's adaptive ``k``.

        Raises:
            RuntimeError: If no encoder stream is active.
            ValueError: If ``symbol`` or ``context`` is out of range.
        """
        writer = self._writer
        if self._mode != _MODE_ENCODING or writer is None:
            raise RuntimeError("Golomb-Rice encoder is not active; call start_encoder first.")
        if not 0 <= context < self._context_count:
            raise ValueError(
                f"Context ID must be in [0, {self._context_count - 1}]; got {context}."
            )
        if not 0 <= symbol < self._alphabet_size:
            raise ValueError(f"Symbol must be in [0, {self._alphabet_size - 1}]; got {symbol}.")
        a_value = self._a[context]
        k = _derive_k_unchecked(a_value, self._n[context])
        # Quotient counts k-sized blocks; remainder is the low k bits.
        writer.write_unary(symbol >> k)
        if k > 0:
            writer.write_bits(symbol & ((1 << k) - 1), k)
        n_value = self._n[context] + 1
        a_value += symbol
        if n_value >= RESCALE_THRESHOLD:
            # Halve the sum and count (floor) so context statistics stay bounded.
            a_value = max(1, a_value // 2)
            n_value = max(1, n_value // 2)
        self._a[context] = a_value
        self._n[context] = n_value

    def encode_bypass(self, value: int, nbits: int) -> None:
        """Reject bypass writes with ``NotImplementedError``; no bypass stream exists."""
        raise NotImplementedError(
            "Golomb-Rice backend has no bypass stream; "
            f"encode_bypass(value={value}, nbits={nbits}) is unsupported."
        )

    def finish(self) -> tuple[bytes, bytes]:
        """Finalize the stream and return deterministic ``(coder_metadata, payload)``.

        Raises:
            RuntimeError: If no encoder stream is active or it was already
                finalized.
        """
        if self._mode != _MODE_ENCODING or self._writer is None:
            raise RuntimeError("Golomb-Rice encoder is not active; call start_encoder first.")
        payload = self._writer.finish()
        metadata = _serialize_metadata(self._context_count, self._alphabet_size)
        self._writer = None
        self._mode = _MODE_FINISHED
        return metadata, payload

    def start_decoder(self, coder_metadata: bytes, payload: bytes) -> None:
        """Reset decoder state and validate metadata and payload bytes.

        Raises:
            TypeError: If metadata or payload is not bytes.
            ValueError: If metadata is corrupt, unsupported or mismatched.
        """
        if not isinstance(coder_metadata, bytes):
            raise TypeError(f"coder_metadata must be bytes; got {type(coder_metadata).__name__}.")
        if not isinstance(payload, bytes):
            raise TypeError(f"payload must be bytes; got {type(payload).__name__}.")
        context_total, symbol_total = _parse_metadata(coder_metadata)
        self._reset_contexts(context_total, symbol_total)
        self._writer = None
        self._reader = _BitReader(payload)
        self._mode = _MODE_DECODING

    def decode_symbol(self, context: int) -> int:
        """Decode the next symbol with the context's adaptive ``k``.

        Returns:
            The decoded non-negative mapped symbol.

        Raises:
            RuntimeError: If no decoder stream is active.
            TypeError: If ``context`` is not an integer or is a boolean.
            ValueError: If ``context`` is out of range, the payload is
                truncated/overrun, or the decoded symbol is outside the
                alphabet.
        """
        reader = self._reader
        if self._mode != _MODE_DECODING or reader is None:
            raise RuntimeError("Golomb-Rice decoder is not active; call start_decoder first.")
        context_id = self._validate_context(context)
        return self.decode_symbol_trusted(context_id)

    def decode_symbol_trusted(self, context: int) -> int:
        """Decode the next symbol for a codec-validated context ID.

        Returns:
            The decoded non-negative mapped symbol.

        Raises:
            RuntimeError: If no decoder stream is active.
            ValueError: If ``context`` is out of range, the payload is
                truncated/overrun, or the decoded symbol is outside the
                alphabet.
        """
        reader = self._reader
        if self._mode != _MODE_DECODING or reader is None:
            raise RuntimeError("Golomb-Rice decoder is not active; call start_decoder first.")
        if not 0 <= context < self._context_count:
            raise ValueError(
                f"Context ID must be in [0, {self._context_count - 1}]; got {context}."
            )
        k = _derive_k_unchecked(self._a[context], self._n[context])
        symbol = reader.read_golomb_rice(k)
        if not 0 <= symbol < self._alphabet_size:
            raise ValueError(
                f"Decoded symbol {symbol} is outside alphabet size {self._alphabet_size}."
            )
        a_value = self._a[context] + symbol
        n_value = self._n[context] + 1
        if n_value >= RESCALE_THRESHOLD:
            # Mirror the encoder's bounded-statistics rescale exactly.
            a_value = max(1, a_value // 2)
            n_value = max(1, n_value // 2)
        self._a[context] = a_value
        self._n[context] = n_value
        return symbol

    def decode_bypass(self, nbits: int) -> int:
        """Reject bypass reads with ``NotImplementedError``; no bypass stream exists."""
        raise NotImplementedError(
            "Golomb-Rice backend has no bypass stream; "
            f"decode_bypass(nbits={nbits}) is unsupported."
        )

    def _reset_contexts(self, context_count: int, alphabet_size: int) -> None:
        self._context_count = context_count
        self._alphabet_size = alphabet_size
        self._a = [1] * context_count
        self._n = [1] * context_count

    def _validate_context(self, context: object) -> int:
        value = _require_integer(context, "context")
        if not 0 <= value < self._context_count:
            raise ValueError(f"Context ID must be in [0, {self._context_count - 1}]; got {value}.")
        return value


class _BitWriter:
    """MSB-first bit packer with deterministic zero padding."""

    def __init__(self) -> None:
        self._output = bytearray()
        self._current = 0
        self._bit_count = 0

    def write_bit(self, bit: int) -> None:
        # Append one bit at the low end of the current partial byte.
        self._current = (self._current << 1) | bit
        self._bit_count += 1
        if self._bit_count == _BITS_PER_BYTE:
            self._output.append(self._current)
            self._current = 0
            self._bit_count = 0

    def write_unary(self, quotient: int) -> None:
        remaining = quotient
        while remaining:
            space = _BITS_PER_BYTE - self._bit_count
            take = space if space < remaining else remaining
            # Shift in 'take' zero quotient bits and flush on a full byte.
            self._current <<= take
            self._bit_count += take
            remaining -= take
            if self._bit_count == _BITS_PER_BYTE:
                self._output.append(self._current)
                self._current = 0
                self._bit_count = 0
        self._current = (self._current << 1) | 1
        self._bit_count += 1
        if self._bit_count == _BITS_PER_BYTE:
            self._output.append(self._current)
            self._current = 0
            self._bit_count = 0

    def write_bits(self, value: int, nbits: int) -> None:
        remaining = nbits
        while remaining:
            space = _BITS_PER_BYTE - self._bit_count
            take = space if space < remaining else remaining
            # Shift out already-written high bits, then mask the low 'take' bits.
            chunk = (value >> (remaining - take)) & ((1 << take) - 1)
            self._current = (self._current << take) | chunk
            self._bit_count += take
            remaining -= take
            if self._bit_count == _BITS_PER_BYTE:
                self._output.append(self._current)
                self._current = 0
                self._bit_count = 0

    def finish(self) -> bytes:
        if self._bit_count > 0:
            # Left-shift the partial byte so unused low bits are zero padding.
            self._output.append(self._current << (_BITS_PER_BYTE - self._bit_count))
            self._current = 0
            self._bit_count = 0
        return bytes(self._output)


class _BitReader:
    """MSB-first bit reader that rejects truncated or overrun payloads."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._byte_index = 0
        self._bit_index = 0

    def read_bit(self) -> int:
        if self._byte_index >= len(self._payload):
            raise ValueError("Golomb-Rice payload is truncated or overrun.")
        byte = self._payload[self._byte_index]
        # Extract the next MSB-first bit from the tracked byte and bit offset.
        bit = (byte >> (_BITS_PER_BYTE - 1 - self._bit_index)) & 1
        self._bit_index += 1
        if self._bit_index == _BITS_PER_BYTE:
            self._bit_index = 0
            self._byte_index += 1
        return bit

    def read_golomb_rice(self, k: int) -> int:
        payload = self._payload
        length = len(payload)
        byte_index = self._byte_index
        bit_index = self._bit_index
        quotient = 0
        while True:
            if byte_index >= length:
                raise ValueError("Golomb-Rice payload is truncated or overrun.")
            # Extract the next MSB-first bit at the local byte/bit cursor.
            bit = (payload[byte_index] >> (_BITS_PER_BYTE - 1 - bit_index)) & 1
            bit_index += 1
            if bit_index == _BITS_PER_BYTE:
                bit_index = 0
                byte_index += 1
            if bit:
                break
            quotient += 1
        remainder = 0
        for _ in range(k):
            if byte_index >= length:
                raise ValueError("Golomb-Rice payload is truncated or overrun.")
            bit = (payload[byte_index] >> (_BITS_PER_BYTE - 1 - bit_index)) & 1
            # Shift left to append the next bit at the low end in MSB-first order.
            remainder = (remainder << 1) | bit
            bit_index += 1
            if bit_index == _BITS_PER_BYTE:
                bit_index = 0
                byte_index += 1
        self._byte_index = byte_index
        self._bit_index = bit_index
        # Recombine quotient * 2**k + remainder.
        return (quotient << k) | remainder


def derive_k(a: int, n: int) -> int:
    """Derive the clamped Golomb-Rice parameter ``k`` from ``A`` and ``N``.

    Raises:
        TypeError: If ``a`` or ``n`` is not an integer or is a boolean.
        ValueError: If ``a`` or ``n`` is not positive.
    """
    a_value = _require_positive_integer(a, "a")
    n_value = _require_positive_integer(n, "n")
    return _derive_k_unchecked(a_value, n_value)


def _derive_k_unchecked(a: int, n: int) -> int:
    k = 0
    # Smallest k with N * 2**k >= A; compare by shifting instead of dividing.
    while k < MAX_K and (n << k) < a:
        k += 1
    return k


def _serialize_metadata(context_count: int, alphabet_size: int) -> bytes:
    metadata = {
        "version": METADATA_VERSION,
        "backend_id": GOLOMB_RICE_BACKEND_ID,
        "mapper_id": GOLOMB_RICE_MAPPER_ID,
        "context_count": context_count,
        "alphabet_size": alphabet_size,
    }
    return json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parse_metadata(coder_metadata: bytes) -> tuple[int, int]:
    try:
        text = coder_metadata.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid Golomb-Rice coder metadata: not valid JSON.") from exc
    try:
        decoded = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid Golomb-Rice coder metadata: not valid JSON.") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid Golomb-Rice coder metadata: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
            "Invalid Golomb-Rice coder metadata: expected a JSON object."
        )
    try:
        schema = GolombRiceMetadataSchema.model_validate_json(text)
    except ValidationError as exc:
        raise ValueError(
            f"Invalid Golomb-Rice coder metadata: {format_validation_error(exc)}"
        ) from exc
    return schema.context_count, schema.alphabet_size


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"invalid JSON constant {token}.")


def _require_positive_integer(value: object, name: str) -> int:
    integer = _require_integer(value, name)
    if integer < 1:
        raise ValueError(f"{name} must be positive; got {integer}.")
    return integer


def _require_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
    return int(value)
