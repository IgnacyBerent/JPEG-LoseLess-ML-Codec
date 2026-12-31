import zlib
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from jpg_compress.cli.composition import build_codec, decode_image, encode_image
from jpg_compress.format import read_container, write_container
from tests.factories import DEFAULT_SEED, build_container_bytes, build_image

_GOLDEN_CONTAINER_HEX = (
    "4d4a50470000013d7b226269745f6465707468223a382c226368616e6e656c73223a332c22636f6465725f6d"
    "657461646174615f6c656e677468223a33322c22636f6e746578745f6d6f64656c223a227368617265645f63"
    "617573616c222c226372633332223a35353333393939372c22656e74726f7079223a22676f6c6f6d625f7269"
    "6365222c226578747261223a7b2261223a7b226974656d73223a5b312c6e756c6c2c747275655d2c2273223a"
    "226361665c7530306539227d2c2262223a317d2c22686569676874223a332c226d6f64656c5f68617368223a"
    "6e756c6c2c226d6f64656c5f6964223a6e756c6c2c226d6f64656c5f76657273696f6e223a6e756c6c2c2270"
    "61796c6f61645f6c656e677468223a31302c22707265646963746f72223a226c6f636f5f69222c2276657273"
    "696f6e223a322c227769647468223a347d7b2270726f6265223a22636f6465722d6d65746164617461222c22"
    "76223a317d00017061796c6f6164ff"
)
_GOLDEN_CONTAINER_BYTES = bytes.fromhex(_GOLDEN_CONTAINER_HEX)
_GOLDEN_ENCODED_PAYLOAD_HEX = (
    "0000000000000000000000000000000000000000000000000000100000000000000000000000000000000000"
    "0000000000c00000000000000000000000000000000000000000005180000000000000000000000000000000"
    "00000000000020000000002000000000001cee87380000000000000000000000000000000000000000000000"
    "0000000000000000000000000040"
)
_GOLDEN_ENCODED_PAYLOAD = bytes.fromhex(_GOLDEN_ENCODED_PAYLOAD_HEX)
_GOLDEN_CODER_METADATA = (
    b'{"backend_id":"golomb_rice",'
    b'"backend_metadata":"eyJhbHBoYWJldF9zaXplIjo1MTEsImJhY2tlbmRfaWQiOiJnb2xvbWJfcmljZSIsImNvbnRleHRfY291bnQiOjI3LCJtYXBwZXJfaWQiOiJ6aWd6YWciLCJ2ZXJzaW9uIjoxfQ==",'
    b'"bias_correction":false,'
    b'"bias_parameters":{"rescale_threshold":256},'
    b'"context_model_config":{"context_count":27},'
    b'"context_model_id":"shared_causal",'
    b'"mapper_id":"zigzag",'
    b'"schema_version":1}'
)


def test_container_writer_matches_immutable_golden_v2_bytes_passes(tmp_path: Path) -> None:
    path = tmp_path / "golden.mjc"

    write_container(
        path,
        b"\x00\x01payload\xff",
        width=4,
        height=3,
        channels=3,
        bit_depth=8,
        predictor="loco_i",
        context_model="shared_causal",
        entropy="golomb_rice",
        coder_metadata=b'{"probe":"coder-metadata","v":1}',
        extra={"b": 1, "a": {"s": "caf\u00e9", "items": [1, None, True]}},
    )

    assert path.read_bytes() == _GOLDEN_CONTAINER_BYTES


def test_container_reader_accepts_immutable_golden_v2_bytes_passes(tmp_path: Path) -> None:
    path = tmp_path / "golden.mjc"
    path.write_bytes(_GOLDEN_CONTAINER_BYTES)

    header, payload = read_container(path)

    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (4, 3, 3, 8)
    assert (header.predictor, header.context_model, header.entropy) == (
        "loco_i",
        "shared_causal",
        "golomb_rice",
    )
    assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert header.coder_metadata_length == 32
    assert header.coder_metadata == b'{"probe":"coder-metadata","v":1}'
    assert header.payload_length == 10
    assert payload == b"\x00\x01payload\xff"
    assert header.crc32 == 55339997
    assert header.crc32 == zlib.crc32(payload) & 0xFFFFFFFF
    assert header.extra == {"b": 1, "a": {"s": "caf\u00e9", "items": [1, None, True]}}


def test_custom_codec_golden_payload_and_metadata_roundtrip_is_bit_exact_passes() -> None:
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    codec = build_codec("loco_i", "golomb_rice", "shared_causal")

    encoded = codec.encode(image)

    assert encoded.payload == _GOLDEN_ENCODED_PAYLOAD
    assert encoded.coder_metadata == _GOLDEN_CODER_METADATA
    decoded = build_codec("loco_i", "golomb_rice", "shared_causal").decode(
        encoded.payload,
        encoded.coder_metadata,
        2,
        2,
    )
    np.testing.assert_array_equal(decoded, image)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            _GOLDEN_ENCODED_PAYLOAD[: len(_GOLDEN_ENCODED_PAYLOAD) // 2],
            "truncated or overrun",
        ),
        (
            bytes([_GOLDEN_ENCODED_PAYLOAD[0] ^ 0x01]) + _GOLDEN_ENCODED_PAYLOAD[1:],
            "outside alphabet size 511",
        ),
        (
            _GOLDEN_ENCODED_PAYLOAD[:-1] + bytes([_GOLDEN_ENCODED_PAYLOAD[-1] ^ 0xFF]),
            "Decoded sample out of range",
        ),
    ],
    ids=["truncated", "out-of-alphabet-symbol", "out-of-range-sample"],
)
def test_codec_decode_rejects_corrupted_or_truncated_golden_payload_fails(
    payload: bytes,
    message: str,
) -> None:
    codec = build_codec("loco_i", "golomb_rice", "shared_causal")

    with pytest.raises(ValueError, match=message):
        codec.decode(payload, _GOLDEN_CODER_METADATA, 2, 2)


def test_encode_image_writes_golden_payload_and_metadata_container_passes(tmp_path: Path) -> None:
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    first_path = tmp_path / "first.mjc"
    second_path = tmp_path / "second.mjc"

    encode_image(
        image,
        first_path,
        predictor_id="loco_i",
        entropy_id="golomb_rice",
        context_model_id="shared_causal",
    )
    encode_image(
        image,
        second_path,
        predictor_id="loco_i",
        entropy_id="golomb_rice",
        context_model_id="shared_causal",
    )

    assert first_path.read_bytes() == second_path.read_bytes()
    header, payload = read_container(first_path)
    assert (header.width, header.height, header.channels, header.bit_depth) == (2, 2, 3, 8)
    assert (header.predictor, header.context_model, header.entropy) == (
        "loco_i",
        "shared_causal",
        "golomb_rice",
    )
    assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert payload == _GOLDEN_ENCODED_PAYLOAD
    assert header.coder_metadata == _GOLDEN_CODER_METADATA
    assert header.crc32 == 1789423093
    assert header.crc32 == zlib.crc32(payload) & 0xFFFFFFFF
    decoded = decode_image(first_path)
    np.testing.assert_array_equal(decoded, image)


@pytest.mark.parametrize(
    "raw",
    [
        b"NOPE" + _GOLDEN_CONTAINER_BYTES[4:],
        _GOLDEN_CONTAINER_BYTES[:6],
        _GOLDEN_CONTAINER_BYTES[:12],
        _GOLDEN_CONTAINER_BYTES + b"!",
        _GOLDEN_CONTAINER_BYTES[:-1] + bytes([_GOLDEN_CONTAINER_BYTES[-1] ^ 0xFF]),
    ],
    ids=[
        "wrong-magic",
        "missing-header-length-field",
        "truncated-header",
        "trailing-bytes",
        "corrupt-payload-crc",
    ],
)
def test_read_container_rejects_corrupt_or_malformed_bytes_fails(
    tmp_path: Path,
    raw: bytes,
) -> None:
    path = tmp_path / "invalid.mjc"
    path.write_bytes(raw)

    # Validation may move to Pydantic; pin the domain exception class, not wording.
    with pytest.raises(ValueError):  # noqa: PT011
        read_container(path)


@pytest.mark.parametrize(
    "raw",
    [
        build_container_bytes(header_bytes=b"{not json", payload=b"payload"),
        build_container_bytes(omit_header_keys=("crc32",), payload=b"payload"),
        build_container_bytes(
            predictor="loco_i",
            entropy="golomb_rice",
            model_id="linear",
            model_version="v1",
            model_hash="a" * 64,
        ),
        build_container_bytes(version=1, payload=b"payload"),
    ],
    ids=[
        "malformed-json",
        "missing-required-key",
        "invalid-model-reference",
        "unsupported-version",
    ],
)
def test_decode_image_rejects_malformed_container_headers_fails(
    tmp_path: Path,
    raw: bytes,
) -> None:
    path = tmp_path / "invalid.mjc"
    path.write_bytes(raw)

    # Validation may move to Pydantic; pin the domain exception class, not wording.
    with pytest.raises(ValueError):  # noqa: PT011
        decode_image(path)


@pytest.mark.parametrize(
    ("image", "error"),
    [
        ([[[0, 0, 0]]], TypeError),
        (np.zeros((2, 2), dtype=np.uint8), ValueError),
        (np.zeros((2, 2, 3), dtype=np.uint16), ValueError),
        (np.zeros((0, 2, 3), dtype=np.uint8), ValueError),
    ],
    ids=["non-array", "missing-channel-axis", "wrong-dtype", "zero-height"],
)
def test_encode_image_rejects_malformed_pixel_input_without_output_fails(
    tmp_path: Path,
    image: object,
    error: type[Exception],
) -> None:
    output_path = tmp_path / "must-not-exist.mjc"

    with pytest.raises(error):
        encode_image(
            cast(np.ndarray, image),
            output_path,
            predictor_id="loco_i",
            entropy_id="golomb_rice",
        )

    assert not output_path.exists()
