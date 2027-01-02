import base64
import json
from pathlib import Path

import numpy as np
import pytest

from jpg_compress.cli.application import compress_file, decompress_file
from jpg_compress.contracts import (
    CompressRequest,
    DecompressRequest,
    EntropyBackendIdType,
    PredictorIdType,
)
from jpg_compress.format import read_container
from jpg_compress.utils.images import read_ppm
from tests.factories import DEFAULT_SEED, build_image, write_ppm


@pytest.mark.integration
def test_loco_i_golomb_rice_file_roundtrip_is_lossless_v2_passes(tmp_path: Path) -> None:
    image = build_image(height=5, width=6, seed=DEFAULT_SEED)
    source_ppm = write_ppm(tmp_path / "source.ppm", image)
    container = tmp_path / "image.mjc"

    compress_file(
        CompressRequest(
            input=source_ppm,
            output=container,
            predictor=PredictorIdType.LOCO_I,
            entropy=EntropyBackendIdType.GOLOMB_RICE,
        )
    )

    header, payload = read_container(container)
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (6, 5, 3, 8)
    assert (header.predictor, header.context_model, header.entropy) == (
        "loco_i",
        "shared_causal",
        "golomb_rice",
    )
    assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert header.coder_metadata_length == len(header.coder_metadata) > 0
    assert header.payload_length == len(payload) > 0
    assert container.stat().st_size == len(container.read_bytes())

    output_ppm = tmp_path / "decoded.ppm"
    decompress_file(DecompressRequest(input=container, output=output_ppm))
    np.testing.assert_array_equal(read_ppm(output_ppm), image)

    second_container = tmp_path / "second.mjc"
    compress_file(
        CompressRequest(
            input=source_ppm,
            output=second_container,
            predictor=PredictorIdType.LOCO_I,
            entropy=EntropyBackendIdType.GOLOMB_RICE,
        )
    )
    assert second_container.read_bytes() == container.read_bytes()


@pytest.mark.integration
def test_loco_i_range_file_roundtrip_is_lossless_v2_passes(tmp_path: Path) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 1)
    source_ppm = write_ppm(tmp_path / "source-range.ppm", image)
    container = tmp_path / "range.mjc"

    compress_file(
        CompressRequest(
            input=source_ppm,
            output=container,
            predictor=PredictorIdType.LOCO_I,
            entropy=EntropyBackendIdType.RANGE,
        )
    )

    header, payload = read_container(container)
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (5, 4, 3, 8)
    assert (header.predictor, header.context_model, header.entropy) == (
        "loco_i",
        "shared_causal",
        "range",
    )
    assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert header.coder_metadata_length == len(header.coder_metadata) > 0
    assert header.payload_length == len(payload) > 0
    metadata = json.loads(header.coder_metadata.decode("utf-8"))
    assert metadata["backend_id"] == "range"
    assert metadata["mapper_id"] == "hybrid_token"

    output_ppm = tmp_path / "decoded-range.ppm"
    decompress_file(DecompressRequest(input=container, output=output_ppm))
    np.testing.assert_array_equal(read_ppm(output_ppm), image)

    second_container = tmp_path / "second-range.mjc"
    compress_file(
        CompressRequest(
            input=source_ppm,
            output=second_container,
            predictor=PredictorIdType.LOCO_I,
            entropy=EntropyBackendIdType.RANGE,
        )
    )
    assert second_container.read_bytes() == container.read_bytes()


@pytest.mark.integration
def test_loco_i_rans_file_roundtrip_is_lossless_v2_passes(tmp_path: Path) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 2)
    source_ppm = write_ppm(tmp_path / "source-rans.ppm", image)
    container = tmp_path / "rans.mjc"

    compress_file(
        CompressRequest(
            input=source_ppm,
            output=container,
            predictor=PredictorIdType.LOCO_I,
            entropy=EntropyBackendIdType.RANS,
        )
    )

    header, payload = read_container(container)
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (5, 4, 3, 8)
    assert (header.predictor, header.context_model, header.entropy) == (
        "loco_i",
        "shared_causal",
        "rans",
    )
    assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert header.coder_metadata_length == len(header.coder_metadata) > 0
    assert header.payload_length == len(payload) > 0
    metadata = json.loads(header.coder_metadata.decode("utf-8"))
    assert metadata["backend_id"] == "rans"
    assert metadata["mapper_id"] == "hybrid_token"
    backend_metadata = base64.b64decode(metadata["backend_metadata"], validate=True)
    assert backend_metadata.startswith(b"RANS")

    output_ppm = tmp_path / "decoded-rans.ppm"
    decompress_file(DecompressRequest(input=container, output=output_ppm))
    np.testing.assert_array_equal(read_ppm(output_ppm), image)

    second_container = tmp_path / "second-rans.mjc"
    compress_file(
        CompressRequest(
            input=source_ppm,
            output=second_container,
            predictor=PredictorIdType.LOCO_I,
            entropy=EntropyBackendIdType.RANS,
        )
    )
    assert second_container.read_bytes() == container.read_bytes()
