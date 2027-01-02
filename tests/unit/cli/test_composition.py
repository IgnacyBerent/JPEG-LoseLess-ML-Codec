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

from jpg_compress.cli import composition as composition_module
from jpg_compress.cli.composition import (
    CompositionSession,
    SelectionKey,
    build_codec,
    build_codec_from_header,
    decode_image,
    encode_image,
)
from jpg_compress.codecs.codec import Codec
from jpg_compress.contracts import (
    ContextModelIdType,
    EntropyBackendIdType,
    PredictorIdType,
)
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
    assert codec.bit_depth == 8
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

    header = build_container_header(
        predictor=PredictorIdType.LOCO_I,
        entropy=EntropyBackendIdType.GOLOMB_RICE,
        width=2,
        height=3,
    )
    from_header = build_codec_from_header(header)
    assert isinstance(from_header, Codec)
    assert from_header.bit_depth == 8


def test_build_codec_resolves_rans_components_and_roundtrips_passes() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    codec = build_codec("loco_i", "rans", "shared_causal")
    encoded = codec.encode(image)

    assert isinstance(codec, Codec)
    assert codec.bit_depth == 8
    metadata = _parse_json_object(encoded.coder_metadata)
    assert metadata["schema_version"] == 1
    assert metadata["context_model_id"] == "shared_causal"
    assert metadata["context_model_config"] == {"context_count": 27}
    assert metadata["mapper_id"] == "hybrid_token"
    assert metadata["backend_id"] == "rans"
    assert metadata["bias_correction"] is False
    backend_metadata = base64.b64decode(cast(str, metadata["backend_metadata"]))
    assert backend_metadata.startswith(b"RANS")
    decoded = codec.decode(encoded.payload, encoded.coder_metadata, 2, 3)
    np.testing.assert_array_equal(decoded, image)

    header = build_container_header(
        predictor=PredictorIdType.LOCO_I,
        entropy=EntropyBackendIdType.RANS,
        width=2,
        height=3,
    )
    from_header = build_codec_from_header(header)
    assert isinstance(from_header, Codec)
    assert from_header.bit_depth == 8


@pytest.mark.parametrize(
    ("predictor_id", "entropy_id", "context_model_id", "message"),
    [
        ("unknown", "golomb_rice", "shared_causal", "'unknown' is not a valid PredictorIdType"),
        (
            "masked_cnn",
            "golomb_rice",
            "shared_causal",
            "Predictor 'masked_cnn' is not wired in stage 1",
        ),
        ("loco_i", "unknown", "shared_causal", "'unknown' is not a valid EntropyBackendIdType"),
        (
            "loco_i",
            "golomb_rice",
            "unknown",
            "'unknown' is not a valid ContextModelIdType",
        ),
    ],
    ids=[
        "unknown-predictor",
        "unwired-predictor",
        "unknown-entropy",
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


def test_build_codec_rejects_explicit_model_model_root_and_selection_reference_fails(
    mocker: MockerFixture,
) -> None:
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    for model in ("models/linear/v1", Path("models/linear/v1")):
        with pytest.raises(ValueError, match="requires no model"):
            build_codec("loco_i", "golomb_rice", model=model)
        construct_codec.assert_not_called()
    with pytest.raises(TypeError, match=r"models_root must be a pathlib\.Path"):
        build_codec("loco_i", "golomb_rice", models_root=cast(Path, "models"))

    for model_id, model_version, model_hash, field in (
        ("linear", None, None, "model_id"),
        (None, "v1", None, "model_version"),
        (None, None, "a" * 64, "model_hash"),
    ):
        session = CompositionSession()
        selection = SelectionKey(
            predictor_id=PredictorIdType.LOCO_I,
            entropy_id=EntropyBackendIdType.GOLOMB_RICE,
            context_model_id=ContextModelIdType.SHARED_CAUSAL,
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


@pytest.mark.parametrize(
    ("header", "message"),
    [
        (
            build_container_header(
                predictor=PredictorIdType.MASKED_CNN,
                entropy=EntropyBackendIdType.GOLOMB_RICE,
            ),
            "Predictor 'masked_cnn' is not wired in stage 1",
        ),
        (
            build_container_header(
                predictor=PredictorIdType.LOCO_I,
                entropy=EntropyBackendIdType.GOLOMB_RICE,
                bit_depth=16,
            ),
            "Unsupported bit depth: 16",
        ),
    ],
    ids=["unwired-predictor", "unsupported-bit-depth"],
)
def test_build_codec_from_header_rejects_unwired_components_or_bit_depth_fails(
    header: ContainerHeader, message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        build_codec_from_header(header)


def test_encode_image_writes_deterministic_v2_container_with_stage1_fields_passes(
    tmp_path: Path,
) -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    first_path = tmp_path / "first.mjc"
    second_path = tmp_path / "second.mjc"
    for path in (first_path, second_path):
        encode_image(
            image,
            path,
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
    np.testing.assert_array_equal(decode_image(first_path), image)


def test_decode_image_rejects_invalid_container_before_constructing_codec_fails(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    path = tmp_path / "invalid.mjc"
    cases: list[tuple[str, bytes, str]] = []
    valid_path = tmp_path / "valid.mjc"
    encode_image(
        build_image(height=2, width=2, seed=DEFAULT_SEED),
        valid_path,
        predictor_id="loco_i",
        entropy_id="golomb_rice",
    )
    raw_valid = bytearray(valid_path.read_bytes())
    corrupted_magic = bytearray(raw_valid)
    corrupted_magic[0] ^= 0xFF
    cases.append(("corrupt-magic", bytes(corrupted_magic), "bad magic header"))
    corrupted_crc = bytearray(raw_valid)
    corrupted_crc[-1] ^= 0xFF
    cases.append(("corrupt-crc", bytes(corrupted_crc), "Suma kontrolna"))
    cases.append(
        (
            "loco-model-reference",
            build_container_bytes(
                predictor="loco_i",
                entropy="golomb_rice",
                model_id="linear",
                model_version="v1",
                model_hash="a" * 64,
            ),
            "must not have a model reference",
        )
    )
    cases.append(
        (
            "ml-model-mismatch",
            build_container_bytes(
                predictor="linear",
                entropy="golomb_rice",
                model_id="gbdt",
                model_version="v1",
                model_hash="a" * 64,
            ),
            "does not match predictor",
        )
    )
    prepare_for_header = mocker.patch(
        "jpg_compress.cli.composition.CompositionSession.prepare_for_header",
        side_effect=AssertionError("container must be validated before decoding"),
    )
    for _case, raw, message in cases:
        path.write_bytes(raw)
        with pytest.raises(ValueError, match=re.escape(message)):
            decode_image(path)
        prepare_for_header.assert_not_called()
        prepare_for_header.reset_mock()


def test_encode_image_rejects_invalid_inputs_before_codec_or_file_fails(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    output_path = tmp_path / "must-not-exist.mjc"
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    for model in ("models/linear/v1", Path("models/linear/v1")):
        with pytest.raises(ValueError, match="requires no model"):
            encode_image(
                image,
                output_path,
                predictor_id="loco_i",
                entropy_id="golomb_rice",
                model=model,
            )
        construct_codec.assert_not_called()
        assert not output_path.exists()
    with pytest.raises(
        ValueError, match=re.escape("'unknown' is not a valid EntropyBackendIdType")
    ):
        encode_image(
            image,
            output_path,
            predictor_id="loco_i",
            entropy_id="unknown",
        )
    construct_codec.assert_not_called()
    assert not output_path.exists()
    mocker.stop(construct_codec)
    for malformed, error, message in (
        ([[[0, 0, 0]]], TypeError, r"must be a numpy\.ndarray"),
        (np.empty((2, 2, 2), dtype=np.uint8), ValueError, "must have 3 channels"),
        (np.zeros((2, 2, 3), dtype=np.int16), ValueError, "must have dtype uint8"),
    ):
        with pytest.raises(error, match=message):
            encode_image(
                cast(np.ndarray, malformed),
                output_path,
                predictor_id="loco_i",
                entropy_id="golomb_rice",
            )
        assert not output_path.exists()


def test_composition_session_caches_selection_keys_and_handles_model_roots_passes(
    tmp_path: Path,
) -> None:
    session = CompositionSession()
    selection = SelectionKey(
        predictor_id=PredictorIdType.LOCO_I,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
    )
    first = session.prepare("loco_i", "golomb_rice", "shared_causal")
    second = session.prepare("loco_i", "golomb_rice", "shared_causal")
    third = session.prepare_key(selection)
    assert first is second is third
    initial_selections = session.prepared_selections
    assert initial_selections == (selection,)
    typed_key = SelectionKey(
        PredictorIdType.LOCO_I,
        EntropyBackendIdType.GOLOMB_RICE,
        ContextModelIdType.SHARED_CAUSAL,
    )
    assert hash(selection) == hash(typed_key)
    normalized_model = SelectionKey.from_components(
        "loco_i",
        "golomb_rice",
        "shared_causal",
        model=Path("models/linear/v1"),
    )
    assert normalized_model.model == "models/linear/v1"
    assert normalized_model == SelectionKey(
        PredictorIdType.LOCO_I,
        EntropyBackendIdType.GOLOMB_RICE,
        ContextModelIdType.SHARED_CAUSAL,
        model="models/linear/v1",
    )
    assert not hasattr(selection, "__dict__")
    mutable_selection = cast(Any, selection)
    with pytest.raises(FrozenInstanceError):
        mutable_selection.bit_depth = 16

    root_a = tmp_path / "models-a"
    root_b = tmp_path / "models-b"
    rooted_a = session.prepare("loco_i", "golomb_rice", "shared_causal", models_root=root_a)
    rooted_b = session.prepare("loco_i", "golomb_rice", "shared_causal", models_root=root_b)
    assert len({id(first), id(rooted_a), id(rooted_b)}) == 3
    all_selections = session.prepared_selections
    assert all_selections == (
        typed_key,
        SelectionKey(
            PredictorIdType.LOCO_I,
            EntropyBackendIdType.GOLOMB_RICE,
            ContextModelIdType.SHARED_CAUSAL,
            models_root=root_a,
        ),
        SelectionKey(
            PredictorIdType.LOCO_I,
            EntropyBackendIdType.GOLOMB_RICE,
            ContextModelIdType.SHARED_CAUSAL,
            models_root=root_b,
        ),
    )
    assert session.prepare_key(all_selections[1]) is rooted_a


def test_selection_key_direct_construction_is_trusted_passes() -> None:
    direct_path = Path("models/linear/v1")
    direct = SelectionKey(
        cast(PredictorIdType, "loco_i"),
        cast(EntropyBackendIdType, "golomb_rice"),
        cast(ContextModelIdType, "shared_causal"),
        model=cast(str | None, direct_path),
    )
    assert direct.predictor_id == "loco_i"
    assert not isinstance(direct.predictor_id, PredictorIdType)
    assert direct.entropy_id == "golomb_rice"
    assert not isinstance(direct.entropy_id, EntropyBackendIdType)
    assert direct.context_model_id == "shared_causal"
    assert not isinstance(direct.context_model_id, ContextModelIdType)
    assert direct.model is direct_path
    assert isinstance(direct.model, Path)
    assert not hasattr(direct, "__dict__")


def test_selection_key_and_header_boundaries_normalize_and_validate_passes(
    tmp_path: Path,
) -> None:
    normalized = SelectionKey.from_components(
        "loco_i",
        "golomb_rice",
        "shared_causal",
        model=Path("models/linear/v1"),
        models_root=tmp_path,
    )
    assert normalized.predictor_id is PredictorIdType.LOCO_I
    assert normalized.entropy_id is EntropyBackendIdType.GOLOMB_RICE
    assert normalized.context_model_id is ContextModelIdType.SHARED_CAUSAL
    assert normalized.model == "models/linear/v1"
    assert type(normalized.model) is str
    assert normalized.models_root == tmp_path
    assert not hasattr(normalized, "__dict__")
    with pytest.raises(FrozenInstanceError):
        cast(Any, normalized).predictor_id = PredictorIdType.LINEAR

    with pytest.raises(ValueError, match=re.escape("'unknown' is not a valid PredictorIdType")):
        SelectionKey.from_components("unknown", "golomb_rice")
    with pytest.raises(
        ValueError, match=re.escape("'unknown' is not a valid EntropyBackendIdType")
    ):
        SelectionKey.from_components("loco_i", "unknown")
    with pytest.raises(ValueError, match=re.escape("'unknown' is not a valid ContextModelIdType")):
        SelectionKey.from_components("loco_i", "golomb_rice", "unknown")
    with pytest.raises(TypeError, match=re.escape("model must be a string, pathlib.Path or None")):
        SelectionKey.from_components("loco_i", "golomb_rice", model=cast(Any, 3))
    with pytest.raises(TypeError, match=r"models_root must be a pathlib\.Path"):
        SelectionKey.from_components("loco_i", "golomb_rice", models_root=cast(Path, "models"))

    typed_header = build_container_header(
        predictor=PredictorIdType.LOCO_I,
        entropy=EntropyBackendIdType.GOLOMB_RICE,
    )
    from_header = SelectionKey.from_header(typed_header)
    assert from_header.predictor_id is PredictorIdType.LOCO_I
    assert from_header.entropy_id is EntropyBackendIdType.GOLOMB_RICE
    assert from_header.context_model_id is ContextModelIdType.SHARED_CAUSAL

    path = tmp_path / "normalized.mjc"
    encode_image(
        build_image(height=1, width=1, seed=DEFAULT_SEED),
        path,
        predictor_id="loco_i",
        entropy_id="golomb_rice",
        context_model_id="shared_causal",
    )
    header, _ = read_container(path)
    assert header.predictor is PredictorIdType.LOCO_I
    assert header.entropy is EntropyBackendIdType.GOLOMB_RICE
    assert header.context_model is ContextModelIdType.SHARED_CAUSAL
    assert not hasattr(header, "__dict__")
    with pytest.raises(FrozenInstanceError):
        cast(Any, header).predictor = PredictorIdType.LINEAR
    raw = path.read_bytes()
    header_length = int.from_bytes(raw[4:8], "big")
    raw_header_json = _parse_json_object(raw[8 : 8 + header_length])
    assert raw_header_json["predictor"] == "loco_i"
    assert raw_header_json["entropy"] == "golomb_rice"
    assert raw_header_json["context_model"] == "shared_causal"
    assert type(raw_header_json["predictor"]) is str


def test_prepare_for_header_and_prepared_codec_sequential_reuse_passes(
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
    assert session.prepared_selections[-1] == SelectionKey.from_header(header, models_root=tmp_path)

    ml_header = build_container_header(
        predictor=PredictorIdType.LINEAR,
        entropy=EntropyBackendIdType.GOLOMB_RICE,
    )
    ml_selection = SelectionKey.from_header(ml_header, models_root=Path("models"))
    assert ml_selection == SelectionKey(
        predictor_id=PredictorIdType.LINEAR,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
        models_root=Path("models"),
        model_id=ml_header.model_id,
        model_version=ml_header.model_version,
        model_hash=ml_header.model_hash,
    )
    assert ml_selection.predictor_id is PredictorIdType.LINEAR
    assert ml_selection.model_id == "linear"

    codec = session.prepare("loco_i", "golomb_rice")
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    other = build_image(height=2, width=3, seed=DEFAULT_SEED + 1)
    first = codec.encode(image)
    other_encoded = codec.encode(other)
    second = codec.encode(image)
    assert second == first
    assert other_encoded != first
    np.testing.assert_array_equal(codec.decode(second.payload, second.coder_metadata, 3, 4), image)
    np.testing.assert_array_equal(
        codec.decode(other_encoded.payload, other_encoded.coder_metadata, 2, 3), other
    )


def test_composition_selection_and_builder_seams_reject_invalid_components_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(TypeError, match=re.escape("model must be a string, pathlib.Path or None")):
        SelectionKey.from_components(
            PredictorIdType.LOCO_I,
            EntropyBackendIdType.GOLOMB_RICE,
            model=cast(Any, 3),
        )

    with pytest.raises(ValueError, match="not wired"):
        composition_module._build_context_model("unknown")  # noqa: SLF001
    with pytest.raises(ValueError, match="not wired"):
        composition_module._build_entropy("unknown", cast(Any, object()))  # noqa: SLF001

    class _WrongIdPredictor:
        predictor_id = "wrong_id"

        def predict(
            self,
            buffer: np.ndarray,
            cursor: tuple[int, int, int],
            *,
            bit_depth: int = 8,
        ) -> int:
            _ = buffer, cursor, bit_depth
            return 0

        def predict_channel(
            self,
            buffer: np.ndarray,
            channel: int,
            *,
            bit_depth: int = 8,
        ) -> np.ndarray:
            _ = buffer, channel, bit_depth
            return np.zeros((1, 1), dtype=np.int64)

    monkeypatch.setattr(
        composition_module,
        "get_predictor_factory",
        lambda _predictor_id: lambda **_: _WrongIdPredictor(),
    )
    with pytest.raises(ValueError, match="does not match requested predictor ID"):
        composition_module._build_predictor("loco_i", None)  # noqa: SLF001
