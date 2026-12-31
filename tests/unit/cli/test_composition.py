import base64
import json
import re
import zlib
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.cli.composition import (
    CompositionSession,
    SelectionKey,
    build_codec,
    build_codec_from_header,
    decode_image,
    encode_image,
)
from jpg_compress.codecs.codec import Codec
from jpg_compress.format import ContainerHeader, read_container
from jpg_compress.utils.pixels import CHANNEL_COUNT
from tests.factories import (
    DEFAULT_SEED,
    build_container_bytes,
    build_container_header,
    build_image,
)


def _parse_json_object(data: bytes) -> dict[str, object]:
    parsed = json.loads(data.decode("utf-8"))
    assert isinstance(parsed, dict)
    return cast(dict[str, object], parsed)


def test_build_codec_resolves_stage1_components_and_coder_metadata_passes() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    codec = build_codec("loco_i", "golomb_rice", "shared_causal")

    encoded = codec.encode(image)

    assert isinstance(codec, Codec)
    metadata = _parse_json_object(encoded.coder_metadata)
    assert metadata["schema_version"] == 1
    assert metadata["context_model_id"] == "shared_causal"
    assert metadata["context_model_config"] == {"context_count": 27}
    assert metadata["mapper_id"] == "zigzag"
    assert metadata["backend_id"] == "golomb_rice"
    assert metadata["bias_correction"] is False
    assert metadata["bias_parameters"] == {"rescale_threshold": 256}
    backend_metadata = base64.b64decode(cast(str, metadata["backend_metadata"]))
    backend_parsed = _parse_json_object(backend_metadata)
    assert backend_parsed["version"] == 1
    assert backend_parsed["backend_id"] == "golomb_rice"
    assert backend_parsed["mapper_id"] == "zigzag"
    assert backend_parsed["context_count"] == 27
    decoded = codec.decode(encoded.payload, encoded.coder_metadata, 2, 3)
    np.testing.assert_array_equal(decoded, image)


@pytest.mark.parametrize(
    ("predictor_id", "entropy_id", "context_model_id", "message"),
    [
        (
            "unknown",
            "golomb_rice",
            "shared_causal",
            "Unknown predictor ID 'unknown'",
        ),
        (
            "linear",
            "golomb_rice",
            "shared_causal",
            "Predictor 'linear' is not wired in stage 1",
        ),
        (
            "gbdt",
            "golomb_rice",
            "shared_causal",
            "Predictor 'gbdt' is not wired in stage 1",
        ),
        (
            "masked_cnn",
            "golomb_rice",
            "shared_causal",
            "Predictor 'masked_cnn' is not wired in stage 1",
        ),
        (
            "loco_i",
            "unknown",
            "shared_causal",
            "Unknown entropy coder ID 'unknown'",
        ),
        (
            "loco_i",
            "range",
            "shared_causal",
            "Entropy coder 'range' is not wired in stage 1",
        ),
        (
            "loco_i",
            "rans",
            "shared_causal",
            "Entropy coder 'rans' is not wired in stage 1",
        ),
        (
            "loco_i",
            "golomb_rice",
            "unknown",
            "Unknown or not-yet-wired context model ID 'unknown'",
        ),
    ],
    ids=[
        "unknown-predictor",
        "unwired-linear",
        "unwired-gbdt",
        "unwired-masked-cnn",
        "unknown-entropy",
        "unwired-range",
        "unwired-rans",
        "unknown-context",
    ],
)
def test_build_codec_rejects_unknown_or_unwired_ids_before_constructing_codec_fails(
    mocker: MockerFixture,
    predictor_id: str,
    entropy_id: str,
    context_model_id: str,
    message: str,
) -> None:
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        build_codec(predictor_id, entropy_id, context_model_id)

    construct_codec.assert_not_called()


@pytest.mark.parametrize(
    "model",
    ["models/linear/v1", Path("models/linear/v1")],
    ids=["string-reference", "path-reference"],
)
def test_build_codec_rejects_explicit_model_for_loco_i_before_constructing_codec_fails(
    mocker: MockerFixture,
    model: str | Path,
) -> None:
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )

    with pytest.raises(ValueError, match="requires no model"):
        build_codec("loco_i", "golomb_rice", model=model)

    construct_codec.assert_not_called()


@pytest.mark.parametrize(
    ("model_id", "model_version", "model_hash", "field"),
    [
        ("linear", None, None, "model_id"),
        (None, "v1", None, "model_version"),
        (None, None, "a" * 64, "model_hash"),
    ],
    ids=["model-id", "model-version", "model-hash"],
)
def test_composition_session_rejects_selection_model_reference_for_loco_i_before_building_fails(
    mocker: MockerFixture,
    model_id: str | None,
    model_version: str | None,
    model_hash: str | None,
    field: str,
) -> None:
    session = CompositionSession()
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    selection = SelectionKey(
        predictor_id="loco_i",
        entropy_id="golomb_rice",
        context_model_id="shared_causal",
        model_id=model_id,
        model_version=model_version,
        model_hash=model_hash,
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"requires no model reference; unsupported selection model reference fields: {field}="
        ),
    ):
        session.prepare_key(selection)

    construct_codec.assert_not_called()
    assert session.prepared_selections == ()


def test_build_codec_rejects_non_path_models_root_fails() -> None:
    models_root = cast(Path, "models")

    with pytest.raises(TypeError, match=r"models_root must be a pathlib\.Path"):
        build_codec("loco_i", "golomb_rice", models_root=models_root)


def test_build_codec_from_header_resolves_stage1_header_passes() -> None:
    header = build_container_header(
        predictor="loco_i",
        entropy="golomb_rice",
        width=2,
        height=3,
    )

    codec = build_codec_from_header(header)

    assert isinstance(codec, Codec)
    assert codec.bit_depth == 8


@pytest.mark.parametrize(
    ("header", "message"),
    [
        (
            build_container_header(predictor="linear", entropy="golomb_rice"),
            "Predictor 'linear' is not wired in stage 1",
        ),
        (
            build_container_header(predictor="loco_i", entropy="range"),
            "Entropy coder 'range' is not wired in stage 1",
        ),
        (
            build_container_header(
                predictor="loco_i",
                entropy="golomb_rice",
                bit_depth=16,
            ),
            "Unsupported bit depth: 16",
        ),
    ],
    ids=["unwired-predictor", "unwired-entropy", "unsupported-bit-depth"],
)
def test_build_codec_from_header_rejects_unwired_components_or_bit_depth_fails(
    header: ContainerHeader,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        build_codec_from_header(header)


def test_encode_image_writes_deterministic_v2_container_with_stage1_fields_passes(
    tmp_path: Path,
) -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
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

    raw = first_path.read_bytes()
    assert raw == second_path.read_bytes()
    assert raw[:4] == b"MJPG"
    header_length = int.from_bytes(raw[4:8], "big")
    raw_header = _parse_json_object(raw[8 : 8 + header_length])
    assert raw_header["version"] == 2
    assert (raw_header["width"], raw_header["height"]) == (4, 3)
    assert raw_header["channels"] == CHANNEL_COUNT
    assert raw_header["bit_depth"] == 8
    assert raw_header["predictor"] == "loco_i"
    assert raw_header["context_model"] == "shared_causal"
    assert raw_header["entropy"] == "golomb_rice"
    assert raw_header["model_id"] is None
    assert raw_header["model_version"] is None
    assert raw_header["model_hash"] is None
    header, payload = read_container(first_path)
    header_end = 8 + header_length
    assert raw[header_end : header_end + header.coder_metadata_length] == header.coder_metadata
    assert raw[header_end + header.coder_metadata_length :] == payload
    assert len(raw) == header_end + header.coder_metadata_length + header.payload_length
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (4, 3, 3, 8)
    assert (header.predictor, header.context_model, header.entropy) == (
        "loco_i",
        "shared_causal",
        "golomb_rice",
    )
    assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert header.coder_metadata_length == len(header.coder_metadata) > 0
    assert header.payload_length == len(payload)
    assert header.crc32 == zlib.crc32(payload) & 0xFFFFFFFF
    assert _parse_json_object(header.coder_metadata)["backend_id"] == "golomb_rice"
    decoded = decode_image(first_path)
    np.testing.assert_array_equal(decoded, image)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("corrupt-magic", "bad magic header"),
        ("corrupt-crc", "Suma kontrolna"),
        ("loco-model-reference", "must not have a model reference"),
        ("ml-model-mismatch", "does not match predictor"),
    ],
    ids=["corrupt-magic", "corrupt-crc", "loco-model-reference", "ml-model-mismatch"],
)
def test_decode_image_rejects_invalid_container_before_constructing_codec_fails(
    tmp_path: Path,
    mocker: MockerFixture,
    case: str,
    message: str,
) -> None:
    path = tmp_path / "invalid.mjc"
    if case in {"corrupt-magic", "corrupt-crc"}:
        encode_image(
            build_image(height=2, width=2, seed=DEFAULT_SEED),
            path,
            predictor_id="loco_i",
            entropy_id="golomb_rice",
        )
        raw = bytearray(path.read_bytes())
        if case == "corrupt-magic":
            raw[0] ^= 0xFF
        else:
            raw[-1] ^= 0xFF
        path.write_bytes(raw)
    elif case == "loco-model-reference":
        path.write_bytes(
            build_container_bytes(
                predictor="loco_i",
                entropy="golomb_rice",
                model_id="linear",
                model_version="v1",
                model_hash="a" * 64,
            )
        )
    else:
        path.write_bytes(
            build_container_bytes(
                predictor="linear",
                entropy="golomb_rice",
                model_id="gbdt",
                model_version="v1",
                model_hash="a" * 64,
            )
        )
    prepare_for_header = mocker.patch(
        "jpg_compress.cli.composition.CompositionSession.prepare_for_header",
        side_effect=AssertionError("container must be validated before decoding"),
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        decode_image(path)

    prepare_for_header.assert_not_called()


@pytest.mark.parametrize(
    "model",
    ["models/linear/v1", Path("models/linear/v1")],
    ids=["string-reference", "path-reference"],
)
def test_encode_image_rejects_explicit_model_for_loco_i_before_codec_or_file_fails(
    mocker: MockerFixture,
    tmp_path: Path,
    model: str | Path,
) -> None:
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    output_path = tmp_path / "must-not-exist.mjc"

    with pytest.raises(ValueError, match="requires no model"):
        encode_image(
            build_image(height=2, width=2, seed=DEFAULT_SEED),
            output_path,
            predictor_id="loco_i",
            entropy_id="golomb_rice",
            model=model,
        )

    construct_codec.assert_not_called()
    assert not output_path.exists()


def test_encode_image_rejects_unwired_entropy_before_writing_file_fails(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "must-not-exist.mjc"

    with pytest.raises(ValueError, match="not wired in stage 1"):
        encode_image(
            build_image(height=2, width=2, seed=DEFAULT_SEED),
            output_path,
            predictor_id="loco_i",
            entropy_id="rans",
        )

    assert not output_path.exists()


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        ([[[0, 0, 0]]], TypeError, r"must be a numpy\.ndarray"),
        (np.empty((2, 2, 2), dtype=np.uint8), ValueError, "must have 3 channels"),
        (np.zeros((2, 2, 3), dtype=np.int16), ValueError, "must have dtype uint8"),
    ],
    ids=["not-array", "wrong-channels", "wrong-dtype"],
)
def test_encode_image_rejects_malformed_public_image_before_writing_file_fails(
    tmp_path: Path,
    image: object,
    error: type[Exception],
    message: str,
) -> None:
    output_path = tmp_path / "must-not-exist.mjc"

    with pytest.raises(error, match=message):
        encode_image(
            cast(np.ndarray, image),
            output_path,
            predictor_id="loco_i",
            entropy_id="golomb_rice",
        )

    assert not output_path.exists()


def test_composition_session_caches_prepared_codec_by_immutable_selection_key_passes() -> None:
    session = CompositionSession()
    selection = SelectionKey(
        predictor_id="loco_i",
        entropy_id="golomb_rice",
        context_model_id="shared_causal",
    )

    first = session.prepare("loco_i", "golomb_rice", "shared_causal")
    second = session.prepare("loco_i", "golomb_rice", "shared_causal")
    third = session.prepare_key(selection)

    assert first is second is third
    assert session.prepared_selections == (selection,)
    assert hash(selection) == hash(SelectionKey("loco_i", "golomb_rice", "shared_causal"))
    assert SelectionKey(
        "loco_i",
        "golomb_rice",
        "shared_causal",
        model=Path("models/linear/v1"),
    ) == SelectionKey(
        "loco_i",
        "golomb_rice",
        "shared_causal",
        model="models/linear/v1",
    )
    mutable_selection = cast(Any, selection)
    with pytest.raises(FrozenInstanceError):
        mutable_selection.bit_depth = 16


def test_composition_session_does_not_share_cache_across_selection_keys_passes(
    tmp_path: Path,
) -> None:
    session = CompositionSession()
    root_a = tmp_path / "models-a"
    root_b = tmp_path / "models-b"

    base = session.prepare("loco_i", "golomb_rice", "shared_causal")
    rooted_a = session.prepare(
        "loco_i",
        "golomb_rice",
        "shared_causal",
        models_root=root_a,
    )
    rooted_b = session.prepare(
        "loco_i",
        "golomb_rice",
        "shared_causal",
        models_root=root_b,
    )

    assert len({id(base), id(rooted_a), id(rooted_b)}) == 3
    assert session.prepared_selections == (
        SelectionKey("loco_i", "golomb_rice", "shared_causal"),
        SelectionKey(
            "loco_i",
            "golomb_rice",
            "shared_causal",
            models_root=root_a,
        ),
        SelectionKey(
            "loco_i",
            "golomb_rice",
            "shared_causal",
            models_root=root_b,
        ),
    )
    assert session.prepare_key(session.prepared_selections[1]) is rooted_a


def test_prepare_for_header_resolves_validated_header_to_cached_codec_passes(
    tmp_path: Path,
) -> None:
    session = CompositionSession()
    path = tmp_path / "header.mjc"
    encode_image(
        build_image(height=2, width=2, seed=DEFAULT_SEED),
        path,
        predictor_id="loco_i",
        entropy_id="golomb_rice",
    )
    header, _ = read_container(path)
    prepared = session.prepare(header.predictor, header.entropy, header.context_model)

    resolved = session.prepare_for_header(header)

    assert resolved is prepared
    assert session.prepared_selections == (SelectionKey.from_header(header),)
    rooted = session.prepare_for_header(header, models_root=tmp_path)
    assert rooted is not prepared
    assert session.prepared_selections[-1] == SelectionKey.from_header(
        header,
        models_root=tmp_path,
    )


def test_selection_key_from_header_copies_validated_model_reference_fields_passes() -> None:
    header = build_container_header(predictor="linear", entropy="golomb_rice")

    selection = SelectionKey.from_header(header, models_root=Path("models"))

    assert selection == SelectionKey(
        predictor_id="linear",
        entropy_id="golomb_rice",
        context_model_id="shared_causal",
        models_root=Path("models"),
        model_id=header.model_id,
        model_version=header.model_version,
        model_hash=header.model_hash,
    )
    assert selection.model_id == "linear"


def test_prepared_codec_reuses_sequentially_without_state_leakage_passes() -> None:
    session = CompositionSession()
    codec = session.prepare("loco_i", "golomb_rice")
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    other = build_image(height=2, width=3, seed=DEFAULT_SEED + 1)

    first = codec.encode(image)
    other_encoded = codec.encode(other)
    second = codec.encode(image)

    assert second == first
    assert other_encoded != first
    np.testing.assert_array_equal(
        codec.decode(second.payload, second.coder_metadata, 3, 4),
        image,
    )
    np.testing.assert_array_equal(
        codec.decode(other_encoded.payload, other_encoded.coder_metadata, 2, 3),
        other,
    )
