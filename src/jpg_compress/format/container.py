"""Versioned `.mjc` container format with strict pre-decode validation.

Implements the versioned self-describing container contract of C-ADR-0003, the
deterministic bit-exact serialization rules of C-ADR-0004 and the model
artifact reference validation of C-ADR-0006. Container version 2 files have the
exact layout::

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
import re
import struct
import zlib
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Final, cast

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
_SAFE_VERSION_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_MODEL_HASH_RE: Final = re.compile(r"[0-9a-f]{64}")
_HEADER_MODEL_KEYS: Final = frozenset({"model_id", "model_version", "model_hash"})
_HEADER_REQUIRED_KEYS: Final = _HEADER_MODEL_KEYS | frozenset(
    {
        "version",
        "width",
        "height",
        "channels",
        "bit_depth",
        "predictor",
        "context_model",
        "entropy",
        "coder_metadata_length",
        "payload_length",
        "crc32",
    }
)
_HEADER_MANDATORY_KEYS: Final = _HEADER_REQUIRED_KEYS - _HEADER_MODEL_KEYS
_HEADER_ALLOWED_KEYS: Final = _HEADER_REQUIRED_KEYS | {"extra"}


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
    _validate_header(header)
    if header.coder_metadata_length != len(header.coder_metadata):
        raise ValueError(
            "Container header coder_metadata_length does not match coder metadata bytes."
        )
    if header.payload_length != len(payload):
        raise ValueError("Container header payload_length does not match payload bytes.")
    if header.crc32 != (zlib.crc32(payload) & MAX_CRC32):
        raise ValueError("Container header crc32 does not match payload bytes.")
    header_bytes = json.dumps(
        _header_to_mapping(header),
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
    header = _header_from_mapping(raw_header)
    _validate_header(header)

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


def _header_from_mapping(raw_header: dict[str, object]) -> ContainerHeader:
    _validate_header_keys(raw_header)
    return ContainerHeader(
        version=cast(int, raw_header["version"]),
        width=cast(int, raw_header["width"]),
        height=cast(int, raw_header["height"]),
        channels=cast(int, raw_header["channels"]),
        bit_depth=cast(int, raw_header["bit_depth"]),
        predictor=cast(str, raw_header["predictor"]),
        entropy=cast(str, raw_header["entropy"]),
        crc32=cast(int, raw_header["crc32"]),
        extra=cast(dict[str, object] | None, raw_header.get("extra")),
        context_model=cast(str, raw_header["context_model"]),
        model_id=cast(str | None, raw_header.get("model_id")),
        model_version=cast(str | None, raw_header.get("model_version")),
        model_hash=cast(str | None, raw_header.get("model_hash")),
        coder_metadata_length=cast(int, raw_header["coder_metadata_length"]),
        payload_length=cast(int, raw_header["payload_length"]),
    )


def _validate_header_keys(raw_header: dict[str, object]) -> None:
    keys = set(raw_header)
    unknown = sorted(keys - _HEADER_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"Unknown container header key(s): {', '.join(unknown)}.")
    missing = sorted(_HEADER_MANDATORY_KEYS - keys)
    if missing:
        raise ValueError(f"Missing required container header key(s): {', '.join(missing)}.")


def _validate_header(header: ContainerHeader) -> None:
    _validate_version(header.version)
    _validate_image_metadata(header.width, header.height, header.channels, header.bit_depth)
    _validate_component_ids(header.predictor, header.context_model, header.entropy)
    _validate_lengths_and_crc(
        header.coder_metadata_length,
        header.payload_length,
        header.crc32,
    )
    _validate_extra(header.extra)
    _validate_model_reference(
        header.predictor,
        header.model_id,
        header.model_version,
        header.model_hash,
    )


def _validate_version(version: object) -> None:
    value = _require_header_integer(version, "version")
    if value != VERSION:
        raise ValueError(
            "Nieobsługiwana wersja formatu (unsupported container version): "
            f"{value} (oczekiwano {VERSION})."
        )


def _validate_image_metadata(
    width: object,
    height: object,
    channels: object,
    bit_depth: object,
) -> None:
    _require_header_integer(width, "width", minimum=1)
    _require_header_integer(height, "height", minimum=1)
    channel_value = _require_header_integer(channels, "channels")
    if channel_value != REQUIRED_CHANNELS:
        raise ValueError(
            f"Unsupported container channels={channel_value}; "
            f"this codec requires {REQUIRED_CHANNELS} channels."
        )
    _require_header_integer(
        bit_depth,
        "bit_depth",
        minimum=MIN_BIT_DEPTH,
        maximum=MAX_BIT_DEPTH,
    )


def _validate_component_ids(
    predictor: object,
    context_model: object,
    entropy: object,
) -> None:
    _validate_component_id(predictor, "predictor", PREDICTOR_IDS)
    _validate_component_id(context_model, "context_model", CONTEXT_MODEL_IDS)
    _validate_component_id(entropy, "entropy", ENTROPY_IDS)


def _validate_component_id(value: object, name: str, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"Invalid container header {name}: expected a non-empty string; got {value!r}."
        )
    if value not in allowed:
        known = ", ".join(sorted(allowed))
        raise ValueError(f"Unknown container {name} ID {value!r}; known IDs: {known}.")
    return value


def _validate_lengths_and_crc(
    coder_metadata_length: object,
    payload_length: object,
    crc32: object,
) -> None:
    _require_header_integer(coder_metadata_length, "coder_metadata_length", minimum=0)
    _require_header_integer(payload_length, "payload_length", minimum=0)
    _require_header_integer(crc32, "crc32", minimum=0, maximum=MAX_CRC32)


def _validate_model_reference(
    predictor: str,
    model_id: object,
    model_version: object,
    model_hash: object,
) -> None:
    fields = (
        ("model_id", model_id),
        ("model_version", model_version),
        ("model_hash", model_hash),
    )
    if predictor == LOCO_I_ID:
        for name, value in fields:
            if value is not None:
                raise ValueError(
                    f"Predictor {LOCO_I_ID!r} must not have a model reference; "
                    f"header field {name!r} must be absent or null, got {value!r}."
                )
        return
    if predictor not in ML_PREDICTOR_IDS:
        return
    resolved = {name: _require_model_field(value, name, predictor) for name, value in fields}
    if resolved["model_id"] != predictor:
        raise ValueError(
            f"Model reference model_id {resolved['model_id']!r} does not match "
            f"predictor {predictor!r}."
        )
    if not _SAFE_VERSION_RE.fullmatch(resolved["model_version"]):
        raise ValueError(
            f"Invalid model_version {resolved['model_version']!r}; expected a safe "
            "non-empty version identifier."
        )
    if not _MODEL_HASH_RE.fullmatch(resolved["model_hash"]):
        raise ValueError(
            f"Invalid model_hash {resolved['model_hash']!r}; expected 64 lowercase "
            "hexadecimal characters."
        )


def _require_model_field(value: object, name: str, predictor: str) -> str:
    if value is None:
        raise ValueError(
            f"Predictor {predictor!r} requires a complete model reference "
            f"(model_id, model_version, model_hash); missing or null {name}."
        )
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"Invalid model reference field {name!r}: expected a non-empty string; got {value!r}."
        )
    return value


def _validate_extra(extra: object) -> None:
    if extra is None:
        return
    if not isinstance(extra, dict):
        raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
            f"Container header field 'extra' must be a JSON object or null; "
            f"got {type(extra).__name__}."
        )
    _validate_json_object(extra, "extra")


def _validate_json_object(value: dict[object, object], path: str) -> None:
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
                f"Container header {path} keys must be strings; got {type(key).__name__}."
            )
        _validate_json_value(item, f"{path}.{key}")


def _validate_json_value(value: object, path: str) -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
            f"Container header {path} must not contain floating-point values."
        )
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        _validate_json_object(cast(dict[object, object], value), path)
        return
    raise ValueError(f"Container header {path} has unsupported JSON type {type(value).__name__}.")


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


def _require_header_integer(
    value: object,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
            f"Container header field {name!r} must be an integer; got {type(value).__name__}."
        )
    integer = int(value)
    if minimum is not None and integer < minimum:
        raise ValueError(f"Container header field {name!r} must be >= {minimum}; got {integer}.")
    if maximum is not None and integer > maximum:
        raise ValueError(f"Container header field {name!r} must be <= {maximum}; got {integer}.")
    return integer
