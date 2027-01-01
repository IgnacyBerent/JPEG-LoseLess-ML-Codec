"""Versioned `.mjc` container format with strict pre-decode validation.

Implements the versioned self-describing container contract of C-ADR-0003, the
deterministic bit-exact serialization rules of C-ADR-0004, the model artifact
reference validation of C-ADR-0006 and the untrusted-edge validation boundary
of C-ADR-0007. Container version 2 files have the exact layout::

    magic bytes ``MJPG`` | header length (4-byte big-endian unsigned) |
    UTF-8 JSON header | coder metadata section | payload bytes

The JSON header has no duplicate, unknown or missing required keys and records
``version`` (must be ``2``), image metadata (``width``, ``height``,
``channels`` and ``bit_depth``), stable component IDs (``predictor``,
``context_model`` and ``entropy``), the model reference (``model_id``,
``model_version`` and ``model_hash``), ``coder_metadata_length``,
``payload_length``, ``crc32`` and the optional JSON object ``extra``. Stable
predictor IDs are ``loco_i``, ``linear``, ``gbdt`` and ``masked_cnn``;
``loco_i`` must have all model fields absent or null, while each ML predictor
requires ``model_id`` equal to its method ID, a safe ``model_version`` and a
64-character lowercase hexadecimal SHA-256 ``model_hash``. ``context_model``
is ``shared_causal`` and ``entropy`` is one of ``golomb_rice``, ``range`` or
``rans``.

Header schema validation is performed once by the strict Pydantic edge model in
``jpg_compress.contracts`` and converted into the frozen internal
:class:`ContainerHeader` contract; framing, duplicate-key/NaN rejection, UTF-8,
section lengths and CRC32 remains explicit here.

The coder metadata section contains exactly ``coder_metadata_length`` bytes;
the remaining bytes are exactly the payload with ``payload_length`` bytes and
CRC32 ``zlib.crc32(payload) & 0xFFFFFFFF``. Header serialization is sorted-key
compact ASCII-compatible UTF-8 JSON without timestamps or floating-point
values, so identical inputs produce identical bytes across locales and
platforms. All header, identifier, model reference, length and CRC validation
happens before any coder metadata or pixel decoding. This module contains no
predictor, entropy or codec implementation logic and performs no I/O beyond
reading and writing the supplied path.
"""

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from pydantic import ValidationError

from jpg_compress.contracts import ContainerHeaderSchema, format_validation_error

MAGIC: Final = b"MJPG"
VERSION: Final = 2

LOCO_I_ID: Final = "loco_i"
DEFAULT_CONTEXT_MODEL: Final = "shared_causal"
PREDICTOR_IDS: Final = frozenset({"loco_i", "linear", "gbdt", "masked_cnn"})
ML_PREDICTOR_IDS: Final = frozenset({"linear", "gbdt", "masked_cnn"})
CONTEXT_MODEL_IDS: Final = frozenset({DEFAULT_CONTEXT_MODEL})
ENTROPY_IDS: Final = frozenset({"golomb_rice", "range", "rans"})
REQUIRED_CHANNELS: Final = 3
MIN_BIT_DEPTH: Final = 1
MAX_BIT_DEPTH: Final = 16
MAX_CRC32: Final = 0xFFFFFFFF

_HEADER_LEN: Final = struct.Struct(">I")
_PREFIX_SIZE: Final = len(MAGIC) + _HEADER_LEN.size


class _DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


class _JsonConstantError(ValueError):
    pass


@dataclass(frozen=True, init=False)
class ContainerHeader:
    """Validated metadata of a version 2 ``.mjc`` container.

    Attributes:
        version: Container format version; must equal ``2``.
        width: Positive image width in pixels.
        height: Positive image height in pixels.
        channels: Channel count; must equal ``3`` for the current codec.
        bit_depth: Sample bit depth in ``[1, 16]``.
        predictor: Stable predictor wire ID.
        context_model: Stable context-model wire ID.
        entropy: Stable entropy-backend wire ID.
        model_id: Model method ID for ML predictors, or ``None`` for ``loco_i``.
        model_version: Safe model bundle version identifier for ML predictors.
        model_hash: Lowercase 64-character hexadecimal SHA-256 content hash.
        coder_metadata_length: Non-negative coder metadata section length.
        payload_length: Non-negative payload length.
        crc32: CRC32 over the payload bytes.
        extra: Optional JSON object metadata, or ``None``.
        coder_metadata: Coder metadata bytes reconstructed from the file section.
    """

    version: int
    width: int
    height: int
    channels: int
    bit_depth: int
    predictor: str
    context_model: str
    entropy: str
    model_id: str | None
    model_version: str | None
    model_hash: str | None
    coder_metadata_length: int
    payload_length: int
    crc32: int
    extra: dict[str, object] | None

    def __init__(  # noqa: PLR0913, PLR0917 - fields mirror the container header
        self,
        version: int,
        width: int,
        height: int,
        channels: int,
        bit_depth: int,
        predictor: str,
        entropy: str,
        crc32: int,
        extra: dict[str, object] | None = None,
        *,
        context_model: str = DEFAULT_CONTEXT_MODEL,
        model_id: str | None = None,
        model_version: str | None = None,
        model_hash: str | None = None,
        coder_metadata_length: int = 0,
        payload_length: int = 0,
        coder_metadata: bytes = b"",
    ) -> None:
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "bit_depth", bit_depth)
        object.__setattr__(self, "predictor", predictor)
        object.__setattr__(self, "context_model", context_model)
        object.__setattr__(self, "entropy", entropy)
        object.__setattr__(self, "model_id", model_id)
        object.__setattr__(self, "model_version", model_version)
        object.__setattr__(self, "model_hash", model_hash)
        object.__setattr__(self, "coder_metadata_length", coder_metadata_length)
        object.__setattr__(self, "payload_length", payload_length)
        object.__setattr__(self, "crc32", crc32)
        object.__setattr__(self, "extra", extra)
        object.__setattr__(self, "_coder_metadata", coder_metadata)

    @property
    def coder_metadata(self) -> bytes:
        """Return coder metadata bytes reconstructed from the metadata section."""
        return cast(bytes, getattr(self, "_coder_metadata", b""))


def write_container(  # noqa: PLR0913 - fields mirror the container header
    path: Path,
    payload: bytes,
    *,
    width: int,
    height: int,
    channels: int,
    bit_depth: int,
    predictor: str,
    entropy: str,
    context_model: str = DEFAULT_CONTEXT_MODEL,
    coder_metadata: bytes = b"",
    model_id: str | None = None,
    model_version: str | None = None,
    model_hash: str | None = None,
    extra: dict[str, object] | None = None,
) -> None:
    """Write a deterministic version 2 container file.

    Validates the constructed header and model reference before writing any
    bytes. Identical inputs produce byte-identical files.

    Args:
        path: Destination ``.mjc`` path.
        payload: Compressed payload bytes.
        width: Positive image width.
        height: Positive image height.
        channels: Image channel count; must be ``3``.
        bit_depth: Sample bit depth in ``[1, 16]``.
        predictor: Stable predictor wire ID.
        entropy: Stable entropy-backend wire ID.
        context_model: Stable context-model wire ID.
        coder_metadata: Coder-specific metadata bytes.
        model_id: Model method ID for ML predictors.
        model_version: Safe model bundle version for ML predictors.
        model_hash: Lowercase 64-hex SHA-256 model content hash for ML
            predictors.
        extra: Optional JSON object metadata.

    Raises:
        TypeError: If ``payload`` or ``coder_metadata`` is not bytes.
        ValueError: If any header field, component ID, model reference, extra
            value, length or CRC is invalid.
    """
    if not isinstance(payload, bytes):
        raise TypeError(f"payload must be bytes; got {type(payload).__name__}.")
    if not isinstance(coder_metadata, bytes):
        raise TypeError(f"coder_metadata must be bytes; got {type(coder_metadata).__name__}.")
    header = ContainerHeader(
        version=VERSION,
        width=width,
        height=height,
        channels=channels,
        bit_depth=bit_depth,
        predictor=predictor,
        entropy=entropy,
        crc32=zlib.crc32(payload) & MAX_CRC32,
        extra=extra,
        context_model=context_model,
        model_id=model_id,
        model_version=model_version,
        model_hash=model_hash,
        coder_metadata_length=len(coder_metadata),
        payload_length=len(payload),
        coder_metadata=coder_metadata,
    )
    path.write_bytes(_encode_container(header, payload))


def read_container(path: Path) -> tuple[ContainerHeader, bytes]:
    """Read and strictly validate a version 2 container file.

    Args:
        path: Source ``.mjc`` path.

    Returns:
        The validated :class:`ContainerHeader` with reconstructed
        ``coder_metadata`` bytes and the payload bytes.

    Raises:
        ValueError: If magic, version, header framing/JSON/schema, component
            IDs, model reference, lengths, trailing/truncated bytes or CRC32
            validation fails. Validation completes before returning.
    """
    return _decode_container(path.read_bytes(), path.name)


def _encode_container(header: ContainerHeader, payload: bytes) -> bytes:
    validated = _validated_header(header)
    if validated.coder_metadata_length != len(header.coder_metadata):
        raise ValueError(
            "Container header coder_metadata_length does not match coder metadata bytes."
        )
    if validated.payload_length != len(payload):
        raise ValueError("Container header payload_length does not match payload bytes.")
    if validated.crc32 != (zlib.crc32(payload) & MAX_CRC32):
        raise ValueError("Container header crc32 does not match payload bytes.")
    header_bytes = json.dumps(
        _header_to_mapping(validated),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if len(header_bytes) > MAX_CRC32:
        raise ValueError("Container header is too large for the 4-byte length field.")
    return (
        MAGIC + _HEADER_LEN.pack(len(header_bytes)) + header_bytes + header.coder_metadata + payload
    )


def _decode_container(data: bytes, name: str) -> tuple[ContainerHeader, bytes]:
    if len(data) < len(MAGIC) or data[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{name} nie jest plikiem w formacie MJPG: bad magic header.")
    if len(data) < _PREFIX_SIZE:
        raise ValueError("Truncated container header: missing 4-byte header length field.")

    (header_len,) = _HEADER_LEN.unpack(data[len(MAGIC) : _PREFIX_SIZE])
    header_end = _PREFIX_SIZE + header_len
    if header_end > len(data):
        available = len(data) - _PREFIX_SIZE
        raise ValueError(
            "Truncated or oversized container header: declared header length "
            f"{header_len} exceeds available {available} byte(s)."
        )

    raw_header = _parse_header_json(data[_PREFIX_SIZE:header_end])
    header = _validated_header_from_mapping(raw_header)

    remaining = len(data) - header_end
    total_declared = header.coder_metadata_length + header.payload_length
    if remaining > total_declared:
        raise ValueError(
            "Trailing bytes after container payload: declared coder metadata length "
            f"{header.coder_metadata_length} + payload length {header.payload_length} = "
            f"{total_declared} byte(s), but {remaining} byte(s) follow the header."
        )
    if remaining < total_declared:
        if remaining < header.coder_metadata_length:
            raise ValueError(
                "Truncated coder metadata: header declares coder metadata length "
                f"{header.coder_metadata_length}, but only {remaining} byte(s) are available."
            )
        raise ValueError(
            "Truncated payload or length mismatch: header declares coder metadata length "
            f"{header.coder_metadata_length} and payload length {header.payload_length}, "
            f"but only {remaining - header.coder_metadata_length} payload byte(s) remain."
        )

    metadata_end = header_end + header.coder_metadata_length
    payload_end = metadata_end + header.payload_length
    coder_metadata = data[header_end:metadata_end]
    payload = data[metadata_end:payload_end]
    actual_crc32 = zlib.crc32(payload) & MAX_CRC32
    if actual_crc32 != header.crc32:
        raise ValueError(
            "Suma kontrolna CRC32 danych nie zgadza się "
            f"(oczekiwano {header.crc32:#010x}, otrzymano {actual_crc32:#010x})."
        )
    object.__setattr__(header, "_coder_metadata", coder_metadata)
    return header, payload


def _parse_header_json(header_bytes: bytes) -> dict[str, object]:
    try:
        text = header_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in container header.") from exc
    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except _DuplicateKeyError as exc:
        raise ValueError(f"Duplicate container header JSON key {exc.key!r}.") from None
    except _JsonConstantError as exc:
        raise ValueError(f"Invalid JSON constant in container header: {exc}.") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in container header: {exc.msg}.") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in container header: {exc}.") from exc
    if not isinstance(parsed, dict):
        raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
            "Invalid container header: expected a JSON object."
        )
    return cast(dict[str, object], parsed)


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(key)
        result[key] = value
    return result


def _reject_json_constant(token: str) -> object:
    raise _JsonConstantError(token)


def _validated_header_from_mapping(raw_header: dict[str, object]) -> ContainerHeader:
    try:
        schema = ContainerHeaderSchema.model_validate(raw_header)
    except ValidationError as exc:
        raise ValueError(f"Invalid container header: {format_validation_error(exc)}") from exc
    return _header_from_schema(schema)


def _validated_header(header: ContainerHeader) -> ContainerHeader:
    try:
        schema = ContainerHeaderSchema.model_validate(_header_to_mapping(header))
    except ValidationError as exc:
        raise ValueError(f"Invalid container header: {format_validation_error(exc)}") from exc
    return _header_from_schema(schema)


def _header_from_schema(schema: ContainerHeaderSchema) -> ContainerHeader:
    return ContainerHeader(
        version=schema.version,
        width=schema.width,
        height=schema.height,
        channels=schema.channels,
        bit_depth=schema.bit_depth,
        predictor=schema.predictor.value,
        context_model=schema.context_model.value,
        entropy=schema.entropy.value,
        model_id=schema.model_id,
        model_version=schema.model_version,
        model_hash=schema.model_hash,
        coder_metadata_length=schema.coder_metadata_length,
        payload_length=schema.payload_length,
        crc32=schema.crc32,
        extra=schema.extra,
    )


def _header_to_mapping(header: ContainerHeader) -> dict[str, object]:
    return {
        "version": header.version,
        "width": header.width,
        "height": header.height,
        "channels": header.channels,
        "bit_depth": header.bit_depth,
        "predictor": header.predictor,
        "context_model": header.context_model,
        "entropy": header.entropy,
        "model_id": header.model_id,
        "model_version": header.model_version,
        "model_hash": header.model_hash,
        "coder_metadata_length": header.coder_metadata_length,
        "payload_length": header.payload_length,
        "crc32": header.crc32,
        "extra": header.extra,
    }
