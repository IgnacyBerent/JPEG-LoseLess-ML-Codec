"""Deterministic raw ``.mjc`` container byte factories.

The framing matches version 2 of ``jpg_compress.format.container`` per
C-ADR-0003: magic bytes, big-endian header length, compact sorted-key UTF-8
JSON header, coder metadata section and payload. Coder metadata length,
payload length and CRC32 are derived from the section bytes unless a corruption
override is supplied.
"""

import json
import struct
import zlib
from collections.abc import Iterable, Mapping
from typing import Final

from jpg_compress.format import ContainerHeader
from tests.factories.helpers import sha256_hex

DEFAULT_MAGIC: Final = b"MJPG"
DEFAULT_VERSION: Final = 2
DEFAULT_PAYLOAD: Final = b"\x00\x01\x02\x03payload"
DEFAULT_MODEL_VERSION: Final = "v1"
DEFAULT_MODEL_HASH: Final = sha256_hex(b"jpg-compress-test-model")
_ML_PREDICTOR_IDS: Final = frozenset({"linear", "gbdt", "masked_cnn"})
_HEADER_LEN: Final = struct.Struct(">I")


def _resolved_model_reference(
    predictor: str,
    model_id: str | None,
    model_version: str | None,
    model_hash: str | None,
) -> tuple[str | None, str | None, str | None]:
    if predictor not in _ML_PREDICTOR_IDS:
        return model_id, model_version, model_hash
    return (
        predictor if model_id is None else model_id,
        DEFAULT_MODEL_VERSION if model_version is None else model_version,
        DEFAULT_MODEL_HASH if model_hash is None else model_hash,
    )


def build_container_header(  # noqa: PLR0913 - fields mirror the container header
    *,
    payload: bytes = DEFAULT_PAYLOAD,
    version: int = DEFAULT_VERSION,
    width: int = 4,
    height: int = 3,
    channels: int = 3,
    bit_depth: int = 8,
    predictor: str = "loco_i",
    context_model: str = "shared_causal",
    entropy: str = "rans",
    model_id: str | None = None,
    model_version: str | None = None,
    model_hash: str | None = None,
    coder_metadata: bytes = b"",
    crc32: int | None = None,
    coder_metadata_length: int | None = None,
    payload_length: int | None = None,
    extra: dict[str, object] | None = None,
) -> ContainerHeader:
    """Build a container header deriving lengths and CRC32 from section bytes."""
    resolved_model_id, resolved_model_version, resolved_model_hash = _resolved_model_reference(
        predictor,
        model_id,
        model_version,
        model_hash,
    )
    resolved_crc32 = zlib.crc32(payload) & 0xFFFFFFFF if crc32 is None else crc32
    resolved_metadata_length = (
        len(coder_metadata) if coder_metadata_length is None else coder_metadata_length
    )
    resolved_payload_length = len(payload) if payload_length is None else payload_length
    return ContainerHeader(
        version=version,
        width=width,
        height=height,
        channels=channels,
        bit_depth=bit_depth,
        predictor=predictor,
        entropy=entropy,
        crc32=resolved_crc32,
        extra=extra,
        context_model=context_model,
        model_id=resolved_model_id,
        model_version=resolved_model_version,
        model_hash=resolved_model_hash,
        coder_metadata_length=resolved_metadata_length,
        payload_length=resolved_payload_length,
        coder_metadata=coder_metadata,
    )


def _header_mapping(header: ContainerHeader) -> dict[str, object]:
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


def build_container_bytes(  # noqa: PLR0913 - fields mirror the container header
    *,
    payload: bytes = DEFAULT_PAYLOAD,
    coder_metadata: bytes = b"",
    magic: bytes = DEFAULT_MAGIC,
    header_length: int | None = None,
    version: int = DEFAULT_VERSION,
    width: int = 4,
    height: int = 3,
    channels: int = 3,
    bit_depth: int = 8,
    predictor: str = "loco_i",
    context_model: str = "shared_causal",
    entropy: str = "rans",
    model_id: str | None = None,
    model_version: str | None = None,
    model_hash: str | None = None,
    crc32: int | None = None,
    coder_metadata_length: int | None = None,
    payload_length: int | None = None,
    extra: dict[str, object] | None = None,
    header_overrides: Mapping[str, object] | None = None,
    omit_header_keys: Iterable[str] = (),
    header_bytes: bytes | None = None,
    trailing: bytes = b"",
) -> bytes:
    """Build complete v2 container bytes with consistent lengths and CRC32."""
    if header_bytes is None:
        header = build_container_header(
            payload=payload,
            version=version,
            width=width,
            height=height,
            channels=channels,
            bit_depth=bit_depth,
            predictor=predictor,
            context_model=context_model,
            entropy=entropy,
            model_id=model_id,
            model_version=model_version,
            model_hash=model_hash,
            coder_metadata=coder_metadata,
            crc32=crc32,
            coder_metadata_length=coder_metadata_length,
            payload_length=payload_length,
            extra=extra,
        )
        mapping = _header_mapping(header)
        if header_overrides is not None:
            mapping.update(header_overrides)
        for key in omit_header_keys:
            mapping.pop(key, None)
        header_bytes = json.dumps(
            mapping,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    declared_header_length = len(header_bytes) if header_length is None else header_length
    return (
        magic
        + _HEADER_LEN.pack(declared_header_length)
        + header_bytes
        + coder_metadata
        + payload
        + trailing
    )
