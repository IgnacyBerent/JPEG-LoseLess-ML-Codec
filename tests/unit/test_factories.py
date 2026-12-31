import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from jpg_compress.format import ContainerHeader
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_causal_buffer,
    build_container_bytes,
    build_container_header,
    build_image,
    build_model_bundle,
    build_ppm,
    build_residual_stream,
    compute_bundle_hash,
    sha256_hex,
    write_ppm,
)


def test_seeded_image_factory_is_deterministic() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    same = build_image(height=2, width=3, seed=DEFAULT_SEED)
    other = build_image(height=2, width=3, seed=DEFAULT_SEED + 1)

    assert image.shape == (2, 3, 3)
    assert image.dtype == np.uint8
    np.testing.assert_array_equal(image, same)
    assert not np.array_equal(image, other)


def test_residual_stream_factory_is_signed_and_deterministic() -> None:
    stream = build_residual_stream(shape=(64,), seed=DEFAULT_SEED)
    same = build_residual_stream(shape=(64,), seed=DEFAULT_SEED)

    assert stream.dtype == np.int32
    np.testing.assert_array_equal(stream, same)
    assert np.any(stream < 0)
    assert np.any(stream > 0)
    assert int(stream.min()) >= -255
    assert int(stream.max()) <= 255


def test_causal_buffer_marks_current_and_future_with_sentinel() -> None:
    buffer = build_causal_buffer(
        height=2,
        width=2,
        cursor=(1, 0, 1),
        channels=3,
        sentinel=250,
    )

    assert buffer.shape == (2, 2, 3)
    assert np.all(buffer[:, :, 0] != 250)
    assert np.all(buffer[:, :, 2] == 250)
    assert buffer[0, 0, 1] != 250
    assert buffer[0, 1, 1] == 250
    assert buffer[1, 0, 1] == 250
    assert buffer[1, 1, 1] == 250


def test_container_bytes_header_matches_payload_crc() -> None:
    payload = b"payload-for-factory"
    header = build_container_header(payload=payload)
    assert isinstance(header, ContainerHeader)

    raw = build_container_bytes(payload=payload, width=7, height=5)
    header_length = int.from_bytes(raw[4:8], "big")
    decoded_header = json.loads(raw[8 : 8 + header_length].decode("utf-8"))
    assert decoded_header["crc32"] == header.crc32
    assert raw[8 + header_length :] == payload


def test_container_factory_v2_derives_section_lengths_and_model_reference() -> None:
    payload = b"payload-for-v2"
    coder_metadata = b"metadata-bytes"
    raw = build_container_bytes(
        payload=payload,
        coder_metadata=coder_metadata,
        width=9,
        height=6,
        bit_depth=10,
        predictor="linear",
    )
    header_length = int.from_bytes(raw[4:8], "big")
    decoded_header = json.loads(raw[8 : 8 + header_length].decode("utf-8"))

    assert decoded_header["version"] == 2
    assert decoded_header["predictor"] == "linear"
    assert decoded_header["model_id"] == "linear"
    assert decoded_header["model_version"] == "v1"
    assert isinstance(decoded_header["model_hash"], str)
    assert len(decoded_header["model_hash"]) == 64
    assert decoded_header["coder_metadata_length"] == len(coder_metadata)
    assert decoded_header["payload_length"] == len(payload)
    assert raw[8 + header_length :] == coder_metadata + payload


def test_model_bundle_factory_derives_hashes_from_artifacts(tmp_path: Path) -> None:
    bundle_dir = build_model_bundle(tmp_path / "models", method="masked_cnn")
    metadata = cast(
        dict[str, object],
        json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8")),
    )
    channels = cast(dict[str, dict[str, str]], metadata["channels"])

    assert bundle_dir == tmp_path / "models" / "masked_cnn" / "v1"
    assert set(channels) == set(CHANNEL_ORDER)
    for channel in CHANNEL_ORDER:
        artifact_path = bundle_dir / channels[channel]["filename"]
        assert sha256_hex(artifact_path.read_bytes()) == channels[channel]["sha256"]
    assert metadata["bundle_hash"] == compute_bundle_hash(
        method="masked_cnn",
        version="v1",
        schema_version=1,
        channels=channels,
    )


@pytest.mark.parametrize(
    "mismatch",
    [
        "channel_hash",
        "bundle_hash",
        "missing_channel",
        "extra_channel",
        "schema_version",
        "library_version",
    ],
    ids=[
        "channel-hash",
        "bundle-hash",
        "missing-channel",
        "extra-channel",
        "schema-version",
        "library-version",
    ],
)
def test_model_bundle_factory_mismatch_variants(tmp_path: Path, mismatch: str) -> None:
    bundle_dir = build_model_bundle(tmp_path / "models", mismatch=mismatch)
    metadata = cast(
        dict[str, object],
        json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8")),
    )

    if mismatch == "channel_hash":
        channels = cast(dict[str, dict[str, str]], metadata["channels"])
        artifact = bundle_dir / channels["G"]["filename"]
        assert sha256_hex(artifact.read_bytes()) != channels["G"]["sha256"]
    elif mismatch == "bundle_hash":
        assert metadata["bundle_hash"] == "0" * 64
    elif mismatch == "missing_channel":
        assert not (bundle_dir / "R.joblib").exists()
    elif mismatch == "extra_channel":
        assert (bundle_dir / "X.joblib").exists()
    elif mismatch == "schema_version":
        assert metadata["schema_version"] == 999
    elif mismatch == "library_version":
        libraries = cast(dict[str, str], metadata["libraries"])
        assert all(version == "0.0.0" for version in libraries.values())


def test_ppm_factory_writes_canonical_gbr_as_rgb(tmp_path: Path) -> None:
    image = np.array([[[10, 20, 30]]], dtype=np.uint8)
    path = write_ppm(tmp_path / "one.ppm", image)

    assert path.read_bytes() == b"P6\n1 1\n255\n" + bytes([20, 10, 30])

    first = build_ppm(tmp_path / "first.ppm", height=2, width=3)
    second = build_ppm(tmp_path / "second.ppm", height=2, width=3)
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes().startswith(b"P6\n3 2\n255\n")
