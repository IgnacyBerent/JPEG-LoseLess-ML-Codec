from pathlib import Path

import pytest

from jpg_compress.format import read_container, write_container


def test_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "sample.mjc"
    payload = b"\x00\x01\x02payload"
    write_container(
        path,
        payload,
        width=4,
        height=3,
        channels=3,
        bit_depth=8,
        predictor="loco_i",
        entropy="rans",
    )

    header, decoded_payload = read_container(path)

    assert decoded_payload == payload
    assert (header.width, header.height) == (4, 3)
    assert header.predictor == "loco_i"
    assert header.entropy == "rans"


def test_detects_corruption(tmp_path: Path) -> None:
    path = tmp_path / "sample.mjc"
    write_container(
        path,
        b"payload",
        width=1,
        height=1,
        channels=3,
        bit_depth=8,
        predictor="loco_i",
        entropy="rans",
    )
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(data)

    with pytest.raises(ValueError, match="Suma kontrolna"):
        read_container(path)
