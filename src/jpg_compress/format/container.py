"""Versioned container format for our own encoded files.

Layout:
    magic (4 bytes) | header length (4 bytes, big-endian) |
    UTF-8 JSON header | payload

The JSON header records image metadata, codec identifiers, and a CRC32 of
the payload.  The format is intentionally simple so predictors and entropy
coders can evolve without changing the file framing.
"""

import json
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

MAGIC = b"MJPG"
VERSION = 1
_HEADER_LEN = struct.Struct(">I")
_PREFIX_SIZE = len(MAGIC) + _HEADER_LEN.size


@dataclass(frozen=True)
class ContainerHeader:
    version: int
    width: int
    height: int
    channels: int
    bit_depth: int
    predictor: str
    entropy: str
    crc32: int
    extra: dict[str, object] | None = None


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
    extra: dict[str, object] | None = None,
) -> None:
    header = ContainerHeader(
        version=VERSION,
        width=width,
        height=height,
        channels=channels,
        bit_depth=bit_depth,
        predictor=predictor,
        entropy=entropy,
        crc32=zlib.crc32(payload) & 0xFFFFFFFF,
        extra=extra,
    )
    header_bytes = json.dumps(asdict(header), separators=(",", ":")).encode("utf-8")
    path.write_bytes(MAGIC + _HEADER_LEN.pack(len(header_bytes)) + header_bytes + payload)


def read_container(path: Path) -> tuple[ContainerHeader, bytes]:
    data = path.read_bytes()
    if len(data) < _PREFIX_SIZE or data[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{path.name} nie jest plikiem w formacie MJPG.")

    (header_len,) = _HEADER_LEN.unpack(data[len(MAGIC) : _PREFIX_SIZE])
    header_end = _PREFIX_SIZE + header_len
    if len(data) < header_end:
        raise ValueError("Uszkodzony nagłówek kontenera.")

    try:
        raw_header = json.loads(data[_PREFIX_SIZE:header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Nieprawidłowy nagłówek JSON kontenera.") from exc

    header = ContainerHeader(**raw_header)
    if header.version != VERSION:
        raise ValueError(f"Nieobsługiwana wersja formatu: {header.version} (oczekiwano {VERSION}).")

    payload = data[header_end:]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != header.crc32:
        raise ValueError("Suma kontrolna CRC32 danych nie zgadza się.")

    return header, payload
