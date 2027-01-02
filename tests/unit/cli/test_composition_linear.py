import re
from pathlib import Path

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.cli import composition as composition_module
from jpg_compress.cli.composition import (
    CompositionSession,
    SelectionKey,
    decode_image,
    encode_image,
)
from jpg_compress.codecs.codec import Codec
from jpg_compress.contracts import (
    ContextModelIdType,
    EntropyBackendIdType,
    PredictorIdType,
)
from jpg_compress.format import ModelArtifactError, read_container
from tests.factories import (
    DEFAULT_SEED,
    build_container_header,
    build_image,
    build_model_bundle,
    write_linear_bundle,
)

_MISSING_HASH = "0" * 64


def test_prepare_linear_resolves_explicit_bundle_path_and_reference_passes(
    tmp_path: Path,
) -> None:
    bundle_dir, metadata = write_linear_bundle(tmp_path / "custom-models")
    session = CompositionSession()
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)

    codec = session.prepare("linear", "golomb_rice", model=bundle_dir)

    assert isinstance(codec, Codec)
    assert codec._predictor.predictor_id == "linear"  # noqa: SLF001
    assert len(session.prepared_selections) == 1
    selection = session.prepared_selections[0]
    assert selection.predictor_id is PredictorIdType.LINEAR
    assert selection.entropy_id is EntropyBackendIdType.GOLOMB_RICE
    assert selection.model == str(bundle_dir)
    referenced = session.selection_with_model_reference(selection)
    assert referenced.model_id == "linear"
    assert referenced.model_version == "v1"
    assert referenced.model_hash == metadata.bundle_hash
    encoded = codec.encode(image)
    np.testing.assert_array_equal(
        codec.decode(encoded.payload, encoded.coder_metadata, 2, 3),
        image,
    )


def test_prepare_linear_resolves_explicit_models_root_linear_v1_passes(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    _, metadata = write_linear_bundle(models_root)
    session = CompositionSession()

    codec = session.prepare("linear", "golomb_rice", models_root=models_root)

    assert isinstance(codec, Codec)
    assert codec._predictor.predictor_id == "linear"  # noqa: SLF001
    selection = session.prepared_selections[0]
    assert selection.model is None
    assert selection.models_root == models_root
    referenced = session.selection_with_model_reference(selection)
    assert (referenced.model_id, referenced.model_version, referenced.model_hash) == (
        "linear",
        "v1",
        metadata.bundle_hash,
    )


def test_prepare_linear_resolves_default_models_root_under_cwd_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, metadata = write_linear_bundle(tmp_path / "models")
    monkeypatch.chdir(tmp_path)
    session = CompositionSession()

    codec = session.prepare("linear", "golomb_rice")

    assert isinstance(codec, Codec)
    selection = session.prepared_selections[0]
    assert selection.model is None
    assert selection.models_root is None
    referenced = session.selection_with_model_reference(selection)
    assert referenced.model_hash == metadata.bundle_hash
    assert referenced.model_version == "v1"


def test_prepare_linear_rejects_missing_bundle_directory_fails(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    session = CompositionSession()

    with pytest.raises(
        ModelArtifactError,
        match=re.escape("Model bundle directory does not exist"),
    ):
        session.prepare("linear", "golomb_rice", models_root=tmp_path / "absent")

    construct_codec.assert_not_called()
    assert session.prepared_selections == ()


def test_prepare_linear_rejects_missing_explicit_bundle_path_fails(tmp_path: Path) -> None:
    session = CompositionSession()

    with pytest.raises(
        ModelArtifactError,
        match=re.escape("Model bundle directory does not exist"),
    ):
        session.prepare("linear", "golomb_rice", model=tmp_path / "absent-bundle")

    assert session.prepared_selections == ()


@pytest.mark.parametrize(
    ("mismatch", "fragment"),
    [
        ("channel_hash", "Channel artifact checksum mismatch for G (G.joblib)"),
        ("bundle_hash", "Model bundle hash mismatch"),
        ("missing_channel", "missing required file(s): R.joblib"),
        ("schema_version", "Unsupported model bundle metadata schema_version"),
        ("library_version", "Model bundle library version mismatch for 'joblib'"),
    ],
    ids=["channel-hash", "bundle-hash", "missing-channel", "schema-version", "library-version"],
)
def test_prepare_linear_rejects_invalid_bundle_variants_fails(
    tmp_path: Path,
    mismatch: str,
    fragment: str,
) -> None:
    build_model_bundle(tmp_path, method="linear", mismatch=mismatch)
    session = CompositionSession()

    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        session.prepare("linear", "golomb_rice", models_root=tmp_path)

    assert session.prepared_selections == ()


def test_prepare_linear_rejects_bundle_with_wrong_method_on_explicit_path_fails(
    tmp_path: Path,
) -> None:
    bundle_dir = build_model_bundle(tmp_path, method="gbdt", version="v1")
    session = CompositionSession()

    with pytest.raises(ModelArtifactError, match="Model reference method mismatch"):
        session.prepare("linear", "golomb_rice", model=bundle_dir)


def test_prepare_linear_rejects_model_reference_method_mismatch_fails(tmp_path: Path) -> None:
    write_linear_bundle(tmp_path / "models")
    selection = SelectionKey(
        predictor_id=PredictorIdType.LINEAR,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
        model_id="gbdt",
        model_version="v1",
        model_hash=_MISSING_HASH,
        models_root=tmp_path / "models",
    )
    session = CompositionSession()

    with pytest.raises(
        ValueError,
        match=re.escape("Model reference method mismatch: expected 'linear', got 'gbdt'"),
    ):
        session.prepare_key(selection)


def test_prepare_linear_rejects_bundle_with_wrong_version_on_explicit_path_fails(
    tmp_path: Path,
) -> None:
    bundle_dir, _ = write_linear_bundle(tmp_path / "models", version="v2")
    session = CompositionSession()

    with pytest.raises(ModelArtifactError, match="Model reference version mismatch"):
        session.prepare("linear", "golomb_rice", model=bundle_dir)


def test_prepare_linear_rejects_bundle_with_wrong_hash_on_explicit_path_fails(
    tmp_path: Path,
) -> None:
    bundle_dir, _ = write_linear_bundle(tmp_path / "models")
    selection = SelectionKey(
        predictor_id=PredictorIdType.LINEAR,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
        model=str(bundle_dir),
        model_id="linear",
        model_version="v1",
        model_hash=_MISSING_HASH,
    )
    session = CompositionSession()

    with pytest.raises(
        ModelArtifactError,
        match="Model bundle hash mismatch for expected reference",
    ):
        session.prepare_key(selection)


def test_prepare_for_header_rejects_bundle_reference_hash_mismatch_fails(tmp_path: Path) -> None:
    write_linear_bundle(tmp_path / "models")
    header = build_container_header(
        predictor=PredictorIdType.LINEAR,
        entropy=EntropyBackendIdType.GOLOMB_RICE,
        model_id="linear",
        model_version="v1",
        model_hash=_MISSING_HASH,
    )
    session = CompositionSession()

    with pytest.raises(
        ModelArtifactError,
        match="Model bundle hash mismatch for expected reference",
    ):
        session.prepare_for_header(header, models_root=tmp_path / "models")


def test_prepare_linear_rejects_incomplete_model_reference_fails(tmp_path: Path) -> None:
    write_linear_bundle(tmp_path / "models")
    selection = SelectionKey(
        predictor_id=PredictorIdType.LINEAR,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
        model_id="linear",
        models_root=tmp_path / "models",
    )
    session = CompositionSession()

    with pytest.raises(
        ValueError,
        match="must provide model_id, model_version and model_hash",
    ):
        session.prepare_key(selection)


def test_prepare_linear_loads_bundle_once_per_session_selection_passes(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    models_root = tmp_path / "models"
    write_linear_bundle(models_root)
    load_model_bundle = mocker.spy(composition_module, "load_model_bundle")
    session = CompositionSession()

    first = session.prepare("linear", "golomb_rice", models_root=models_root)
    second = session.prepare("linear", "golomb_rice", models_root=models_root)
    third = session.prepare_key(session.prepared_selections[0])

    assert first is second is third
    assert load_model_bundle.call_count == 1
    assert len(session.prepared_selections) == 1


def test_prepare_for_header_resolves_linear_bundle_reference_passes(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    _, metadata = write_linear_bundle(models_root)
    header = build_container_header(
        predictor=PredictorIdType.LINEAR,
        entropy=EntropyBackendIdType.GOLOMB_RICE,
        model_id="linear",
        model_version="v1",
        model_hash=metadata.bundle_hash,
    )
    session = CompositionSession()

    codec = session.prepare_for_header(header, models_root=models_root)

    assert isinstance(codec, Codec)
    selection = session.prepared_selections[0]
    assert selection.model_id == "linear"
    assert selection.model_version == "v1"
    assert selection.model_hash == metadata.bundle_hash
    assert selection.models_root == models_root
    referenced = session.selection_with_model_reference(selection)
    assert referenced.model_hash == metadata.bundle_hash


def test_encode_decode_image_with_linear_bundle_writes_model_reference_passes(
    tmp_path: Path,
) -> None:
    models_root = tmp_path / "models"
    bundle_dir, metadata = write_linear_bundle(models_root)
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    output = tmp_path / "linear.mjc"

    encode_image(
        image,
        output,
        predictor_id="linear",
        entropy_id="golomb_rice",
        models_root=models_root,
    )
    header, _payload = read_container(output)
    decoded = decode_image(output, models_root=models_root)

    assert header.predictor is PredictorIdType.LINEAR
    assert header.entropy is EntropyBackendIdType.GOLOMB_RICE
    assert (header.model_id, header.model_version, header.model_hash) == (
        "linear",
        "v1",
        metadata.bundle_hash,
    )
    np.testing.assert_array_equal(decoded, image)
    assert bundle_dir == models_root / "linear" / "v1"
