"""Pure adaptive context-conditioned Golomb-Rice entropy backend.

Implements the pure ``EntropyBackend`` symbol-coder boundary of E-ADR-0004 and
the adaptive Golomb-Rice benchmark baseline selected by E-ADR-0001 and
E-ADR-0005 under the integer-only deterministic contract of C-ADR-0004. The
backend consumes mapped non-negative symbols and context IDs only; it never
reads pixels, computes contexts or performs residual mapping. Component IDs
and coder metadata follow the stable deterministic serialization rules of
C-ADR-0003.

Per context the encoder and decoder maintain ``A[ctx]`` and ``N[ctx]``
initialized to ``1``. Before coding each symbol both sides derive ``k`` as the
smallest integer in ``[0, 12]`` with ``(N << k) >= A``, write/read the unary
quotient and ``k`` MSB-first remainder bits, and then update
``A[ctx] += symbol``, ``N[ctx] += 1``, rescaling to ``max(1, A // 2)`` and
``max(1, N // 2)`` when ``N[ctx] >= 64``. The bitstream is packed MSB-first
with deterministic zero padding in the final byte.
"""

import json
from numbers import Integral
from typing import Final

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
_METADATA_KEYS: Final = frozenset(
    {"version", "backend_id", "mapper_id", "context_count", "alphabet_size"}
)


class GolombRiceBackend:
    """Adaptive context-conditioned Golomb-Rice backend.

    Satisfies the pure ``EntropyBackend`` protocol with stable wire IDs
    ``golomb_rice`` and ``zigzag``. Encoder and decoder update per-context
    ``A``/``N`` statistics in identical order; there is no bypass stream.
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

        Args:
            context_count: Positive number of per-context model states.
            alphabet_size: Positive number of non-negative symbol values.

        Raises:
            TypeError: If either argument is not an integer or is a boolean.
            ValueError: If either count is not positive.
        """
        context_total = _require_positive_integer(context_count, "context_count")
        symbol_total = _require_positive_integer(alphabet_size, "alphabet_size")
        self._reset_contexts(context_total, symbol_total)
        self._writer = _BitWriter()
        self._reader = None
        self._mode = _MODE_ENCODING

    def encode_symbol(self, symbol: int, context: int) -> None:
        """Encode one mapped symbol with the context's adaptive ``k``.

        Args:
            symbol: Non-negative mapped symbol in ``[0, alphabet_size - 1]``.
            context: Context ID in ``[0, context_count - 1]``.

        Raises:
            RuntimeError: If no encoder stream is active.
            TypeError: If ``symbol`` or ``context`` is not an integer or is a
                boolean.
            ValueError: If ``symbol`` or ``context`` is out of range.
        """
        if self._mode != _MODE_ENCODING or self._writer is None:
            raise RuntimeError("Golomb-Rice encoder is not active; call start_encoder first.")
        context_id = self._validate_context(context)
        symbol_value = _require_integer(symbol, "symbol")
        if not 0 <= symbol_value < self._alphabet_size:
            raise ValueError(
                f"Symbol must be in [0, {self._alphabet_size - 1}]; got {symbol_value}."
            )

        k = derive_k(self._a[context_id], self._n[context_id])
        quotient = symbol_value >> k
        for _ in range(quotient):
            self._writer.write_bit(0)
        self._writer.write_bit(1)
        if k > 0:
            remainder = symbol_value & ((1 << k) - 1)
            self._writer.write_bits(remainder, k)
        self._update_context(context_id, symbol_value)

    def encode_bypass(self, value: int, nbits: int) -> None:
        """Reject bypass writes because Golomb-Rice has no bypass stream.

        Raises:
            NotImplementedError: Always, with the rejected call details.
        """
        raise NotImplementedError(
            "Golomb-Rice backend has no bypass stream; "
            f"encode_bypass(value={value}, nbits={nbits}) is unsupported."
        )

    def finish(self) -> tuple[bytes, bytes]:
        """Finalize the stream and return deterministic metadata and payload.

        Returns:
            A ``(coder_metadata, payload)`` tuple. Metadata is compact
            sorted-key JSON carrying the schema version, backend ID, mapper ID,
            context count and alphabet size; the payload is bit-packed MSB-first
            with zero padding in the final byte.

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
        """Reset decoder state and validate coder metadata and payload bytes.

        Args:
            coder_metadata: Metadata bytes produced by :meth:`finish`.
            payload: Encoded payload bytes produced by :meth:`finish`.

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

        Args:
            context: Context ID in ``[0, context_count - 1]``.

        Returns:
            The decoded non-negative mapped symbol.

        Raises:
            RuntimeError: If no decoder stream is active.
            TypeError: If ``context`` is not an integer or is a boolean.
            ValueError: If ``context`` is out of range, the payload is
                truncated/overrun, or the decoded symbol is outside the
                alphabet.
        """
        if self._mode != _MODE_DECODING or self._reader is None:
            raise RuntimeError("Golomb-Rice decoder is not active; call start_decoder first.")
        context_id = self._validate_context(context)
        k = derive_k(self._a[context_id], self._n[context_id])
        symbol = self._reader.read_golomb_rice(k)
        if symbol >= self._alphabet_size:
            raise ValueError(
                f"Decoded symbol {symbol} is outside alphabet size {self._alphabet_size}."
            )
        self._update_context(context_id, symbol)
        return symbol

    def decode_bypass(self, nbits: int) -> int:
        """Reject bypass reads because Golomb-Rice has no bypass stream.

        Raises:
            NotImplementedError: Always, with the rejected call details.
        """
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

    def _update_context(self, context: int, symbol: int) -> None:
        a_value = self._a[context] + symbol
        n_value = self._n[context] + 1
        if n_value >= RESCALE_THRESHOLD:
            a_value = max(1, a_value // 2)
            n_value = max(1, n_value // 2)
        self._a[context] = a_value
        self._n[context] = n_value


def derive_k(a: int, n: int) -> int:
    """Derive the clamped Golomb-Rice parameter from ``A`` and ``N``.

    Returns the smallest integer ``k >= 0`` with ``(N << k) >= A``, clamped to
    ``[0, MAX_K]`` using integer shifts only.

    Args:
        a: Positive running magnitude accumulator ``A``.
        n: Positive running count accumulator ``N``.

    Returns:
        The deterministic Golomb-Rice parameter in ``[0, MAX_K]``.

    Raises:
        TypeError: If ``a`` or ``n`` is not an integer or is a boolean.
        ValueError: If ``a`` or ``n`` is not positive.
    """
    a_value = _require_positive_integer(a, "a")
    n_value = _require_positive_integer(n, "n")
    k = 0
    while k < MAX_K and (n_value << k) < a_value:
        k += 1
    return k


class _BitWriter:
    """MSB-first bit packer with deterministic zero padding."""

    def __init__(self) -> None:
        self._output = bytearray()
        self._current = 0
        self._bit_count = 0

    def write_bit(self, bit: int) -> None:
        self._current = (self._current << 1) | bit
        self._bit_count += 1
        if self._bit_count == _BITS_PER_BYTE:
            self._output.append(self._current)
            self._current = 0
            self._bit_count = 0

    def write_bits(self, value: int, nbits: int) -> None:
        for shift in range(nbits - 1, -1, -1):
            self.write_bit((value >> shift) & 1)

    def finish(self) -> bytes:
        if self._bit_count > 0:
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
        bit = (byte >> (_BITS_PER_BYTE - 1 - self._bit_index)) & 1
        self._bit_index += 1
        if self._bit_index == _BITS_PER_BYTE:
            self._bit_index = 0
            self._byte_index += 1
        return bit

    def read_golomb_rice(self, k: int) -> int:
        quotient = 0
        while self.read_bit() == 0:
            quotient += 1
        remainder = 0
        for _ in range(k):
            remainder = (remainder << 1) | self.read_bit()
        return (quotient << k) | remainder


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
        decoded = json.loads(coder_metadata.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid Golomb-Rice coder metadata: not valid JSON.") from exc
    if not isinstance(decoded, dict):
        raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
            "Invalid Golomb-Rice coder metadata: expected a JSON object."
        )
    keys = set(decoded)
    if keys != _METADATA_KEYS:
        missing = sorted(_METADATA_KEYS - keys)
        unexpected = sorted(keys - _METADATA_KEYS)
        raise ValueError(
            f"Invalid Golomb-Rice coder metadata keys: missing={missing}, unexpected={unexpected}."
        )
    if not _is_plain_int(decoded["version"]) or decoded["version"] != METADATA_VERSION:
        raise ValueError(
            f"Unsupported Golomb-Rice metadata version: {decoded['version']!r}; "
            f"expected {METADATA_VERSION}."
        )
    if decoded["backend_id"] != GOLOMB_RICE_BACKEND_ID:
        raise ValueError(f"Golomb-Rice metadata backend_id mismatch: {decoded['backend_id']!r}.")
    if decoded["mapper_id"] != GOLOMB_RICE_MAPPER_ID:
        raise ValueError(f"Golomb-Rice metadata mapper_id mismatch: {decoded['mapper_id']!r}.")
    context_count = _metadata_positive_int(decoded["context_count"], "context_count")
    alphabet_size = _metadata_positive_int(decoded["alphabet_size"], "alphabet_size")
    return context_count, alphabet_size


def _metadata_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
            f"Golomb-Rice metadata {name} must be a positive integer; got {value!r}."
        )
    integer = int(value)
    if integer < 1:
        raise ValueError(f"Golomb-Rice metadata {name} must be a positive integer; got {integer}.")
    return integer


def _is_plain_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, Integral)


def _require_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
    return int(value)


def _require_positive_integer(value: object, name: str) -> int:
    integer = _require_integer(value, name)
    if integer < 1:
        raise ValueError(f"{name} must be positive; got {integer}.")
    return integer
