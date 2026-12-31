"""Deterministic raw ``.mjc`` container byte factories.

The framing matches ``jpg_compress.format.container`` v1 per C-ADR-0003:
magic bytes, big-endian header length, compact UTF-8 JSON header and payload.
Payload length is derived from the payload bytes and CRC32 from those same
bytes unless a corruption override is supplied.
"""

import json
import struct
import zlib
from dataclasses import asdict
from typing import Final

from jpg_compress.format import ContainerHeader

DEFAULT_MAGIC: Final = b"MJPG"
DEFAULT_VERSION: Final = 1
DEFAULT_PAYLOAD: Final = b"\x00\x01\x02\x03payload"
_HEADER_LEN: Final = struct.Struct(">I")


def build_container_header(  # noqa: PLR0913 - fields mirror the container header
    *,
    payload: bytes = DEFAULT_PAYLOAD,
    version: int = DEFAULT_VERSION,
    width: int = 4,
    height: int = 3,
    channels: int = 3,
    bit_depth: int = 8,
    predictor: str = "loco_i",
    entropy: str = "rans",
    crc32: int | None = None,
    extra: dict[str, object] | None = None,
) -> ContainerHeader:
    """Build a container header with CRC32 derived from ``payload`` by default."""
    resolved_crc32 = zlib.crc32(payload) & 0xFFFFFFFF if crc32 is None else crc32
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
    )


def build_container_bytes(  # noqa: PLR0913 - fields mirror the container header
    *,
    payload: bytes = DEFAULT_PAYLOAD,
    magic: bytes = DEFAULT_MAGIC,
    header_length: int | None = None,
    version: int = DEFAULT_VERSION,
    width: int = 4,
    height: int = 3,
    channels: int = 3,
    bit_depth: int = 8,
    predictor: str = "loco_i",
    entropy: str = "rans",
    crc32: int | None = None,
    extra: dict[str, object] | None = None,
) -> bytes:
    """Build complete container bytes with consistent payload, length and CRC32."""
    header = build_container_header(
        payload=payload,
        version=version,
        width=width,
        height=height,
        channels=channels,
        bit_depth=bit_depth,
        predictor=predictor,
        entropy=entropy,
        crc32=crc32,
        extra=extra,
    )
    header_bytes = json.dumps(asdict(header), separators=(",", ":")).encode("utf-8")
    declared_header_length = len(header_bytes) if header_length is None else header_length
    return magic + _HEADER_LEN.pack(declared_header_length) + header_bytes + payload
