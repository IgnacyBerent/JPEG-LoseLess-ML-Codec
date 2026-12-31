from pathlib import Path

import pytest

from jpg_compress.format import read_container
from tests.factories import build_container_bytes


@pytest.mark.integration
def test_container_factory_bytes_roundtrip_through_file(tmp_path: Path) -> None:
    payload = b"\x04\x05payload"
    raw = build_container_bytes(
        payload=payload,
        width=5,
        height=2,
        predictor="loco_i",
        entropy="golomb_rice",
    )
    path = tmp_path / "smoke.mjc"
    path.write_bytes(raw)

    header, decoded_payload = read_container(path)

    assert decoded_payload == payload
    assert (header.width, header.height) == (5, 2)
    assert header.predictor == "loco_i"
    assert header.entropy == "golomb_rice"
