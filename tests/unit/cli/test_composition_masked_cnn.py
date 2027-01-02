import re
from importlib.metadata import PackageNotFoundError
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
from jpg_compress.format import LoadedModelBundle, ModelArtifactError, read_container
from jpg_compress.format.artifacts import DEFAULT_VERSION, validate_metadata
from jpg_compress.predictors.masked_cnn import MaskedCNNChannelModel
from tests.factories import (
    DEFAULT_SEED,
    build_container_header,
    build_image,
    build_masked_cnn_channel_models,
    build_model_bundle,
    build_model_metadata,
)

_MISSING_HASH = "0" * 64


def _fake_bundle(
    *,
    version: str = DEFAULT_VERSION,
    feature_contract_version: str = "v1",
) -> LoadedModelBundle:
    models: dict[str, MaskedCNNChannelModel] = build_masked_cnn_channel_models()
    metadata = validate_metadata(
        build_model_metadata(
            method="masked_cnn",
            version=version,
            overrides={"feature_contract_version": feature_contract_version},
        )
    )
    return LoadedModelBundle(
        predictor=PredictorIdType.MASKED_CNN,
        version=version,
        bundle_hash=metadata.bundle_hash,
        bundle_dir=Path("unused"),
        metadata=metadata,
        channels=models,
    )


def test_prepare_masked_cnn_resolves_explicit_bundle_path_and_reference_passes(
    mocker: MockerFixture,
) -> None:
    fake_bundle = _fake_bundle()
    load_bundle = mocker.patch.object(
        composition_module,
        "load_bundle",
        return_value=fake_bundle,
    )
    session = CompositionSession()
    bundle_path = Path("/custom/models/masked_cnn/v1")

    codec = session.prepare("masked_cnn", "golomb_rice", model=bundle_path)

    assert isinstance(codec, Codec)
    assert codec._predictor.predictor_id == "masked_cnn"  # noqa: SLF001
    load_bundle.assert_called_once_with(
        bundle_path,
        expected_method="masked_cnn",
        expected_version="v1",
        expected_hash=None,
    )
    assert len(session.prepared_selections) == 1
    selection = session.prepared_selections[0]
    assert selection.predictor_id is PredictorIdType.MASKED_CNN
    assert selection.entropy_id is EntropyBackendIdType.GOLOMB_RICE
    assert selection.model == str(bundle_path)
    referenced = session.selection_with_model_reference(selection)
    assert (referenced.model_id, referenced.model_version, referenced.model_hash) == (
        "masked_cnn",
        "v1",
        fake_bundle.bundle_hash,
    )


def test_prepare_masked_cnn_resolves_explicit_models_root_masked_cnn_v1_passes(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    fake_bundle = _fake_bundle()
    load_model_bundle = mocker.patch.object(
        composition_module,
        "load_model_bundle",
        return_value=fake_bundle,
    )
    models_root = tmp_path / "models"
    session = CompositionSession()

    codec = session.prepare("masked_cnn", "golomb_rice", models_root=models_root)

    assert isinstance(codec, Codec)
    assert codec._predictor.predictor_id == "masked_cnn"  # noqa: SLF001
    load_model_bundle.assert_called_once_with(models_root, "masked_cnn", DEFAULT_VERSION)
    selection = session.prepared_selections[0]
    assert selection.model is None
    assert selection.models_root == models_root
    referenced = session.selection_with_model_reference(selection)
    assert (referenced.model_id, referenced.model_version, referenced.model_hash) == (
        "masked_cnn",
        "v1",
        fake_bundle.bundle_hash,
    )


def test_prepare_masked_cnn_resolves_default_models_root_under_cwd_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    fake_bundle = _fake_bundle()
    load_model_bundle = mocker.patch.object(
        composition_module,
        "load_model_bundle",
        return_value=fake_bundle,
    )
    monkeypatch.chdir(tmp_path)
    session = CompositionSession()

    codec = session.prepare("masked_cnn", "golomb_rice")

    assert isinstance(codec, Codec)
    load_model_bundle.assert_called_once_with(Path("models"), "masked_cnn", DEFAULT_VERSION)
    selection = session.prepared_selections[0]
    assert selection.model is None
    assert selection.models_root is None
    referenced = session.selection_with_model_reference(selection)
    assert referenced.model_hash == fake_bundle.bundle_hash
    assert referenced.model_version == "v1"


def test_prepare_masked_cnn_loads_bundle_once_per_session_selection_passes(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    fake_bundle = _fake_bundle()
    load_model_bundle = mocker.patch.object(
        composition_module,
        "load_model_bundle",
        return_value=fake_bundle,
    )
    models_root = tmp_path / "models"
    session = CompositionSession()

    first = session.prepare("masked_cnn", "golomb_rice", models_root=models_root)
    second = session.prepare("masked_cnn", "golomb_rice", models_root=models_root)
    third = session.prepare_key(session.prepared_selections[0])

    assert first is second is third
    assert load_model_bundle.call_count == 1
    assert len(session.prepared_selections) == 1


def test_prepare_masked_cnn_rejects_missing_bundle_directory_and_path_fails(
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
        session.prepare("masked_cnn", "golomb_rice", models_root=tmp_path / "absent")
    with pytest.raises(
        ModelArtifactError,
        match=re.escape("Model bundle directory does not exist"),
    ):
        session.prepare("masked_cnn", "golomb_rice", model=tmp_path / "absent-bundle")

    construct_codec.assert_not_called()
    assert session.prepared_selections == ()


@pytest.mark.parametrize(
    ("mismatch", "fragment"),
    [
        ("channel_hash", "Channel artifact checksum mismatch for G (G.pt)"),
        ("bundle_hash", "Model bundle hash mismatch"),
        ("missing_channel", "missing required file(s): R.pt"),
        ("extra_channel", "unexpected/extraneous file(s): X.pt"),
        ("schema_version", "Unsupported model bundle metadata schema_version"),
        ("library_version", "Model bundle library version mismatch for 'numpy'"),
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
def test_prepare_masked_cnn_rejects_invalid_bundle_variants_fails(
    tmp_path: Path,
    mocker: MockerFixture,
    mismatch: str,
    fragment: str,
) -> None:
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    build_model_bundle(tmp_path, method="masked_cnn", mismatch=mismatch)
    session = CompositionSession()

    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        session.prepare("masked_cnn", "golomb_rice", models_root=tmp_path)

    construct_codec.assert_not_called()
    assert session.prepared_selections == ()


def test_prepare_masked_cnn_rejects_wrong_method_version_and_hash_fails(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    session = CompositionSession()
    wrong_method = build_model_bundle(tmp_path / "wrong-method", method="gbdt", version="v1")
    wrong_version = build_model_bundle(
        tmp_path / "wrong-version", method="masked_cnn", version="v2"
    )
    hash_bundle = build_model_bundle(tmp_path / "hash-bundle", method="masked_cnn", version="v1")
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )

    with pytest.raises(ModelArtifactError, match="Model reference method mismatch"):
        session.prepare("masked_cnn", "golomb_rice", model=wrong_method)
    with pytest.raises(ModelArtifactError, match="Model reference version mismatch"):
        session.prepare("masked_cnn", "golomb_rice", model=wrong_version)
    hash_selection = SelectionKey(
        predictor_id=PredictorIdType.MASKED_CNN,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
        model=str(hash_bundle),
        model_id="masked_cnn",
        model_version="v1",
        model_hash=_MISSING_HASH,
    )
    with pytest.raises(
        ModelArtifactError,
        match="Model bundle hash mismatch for expected reference",
    ):
        session.prepare_key(hash_selection)
    method_mismatch_selection = SelectionKey(
        predictor_id=PredictorIdType.MASKED_CNN,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
        model_id="linear",
        model_version="v1",
        model_hash=_MISSING_HASH,
        models_root=tmp_path,
    )
    with pytest.raises(
        ValueError,
        match=re.escape("Model reference method mismatch: expected 'masked_cnn', got 'linear'"),
    ):
        session.prepare_key(method_mismatch_selection)

    construct_codec.assert_not_called()
    assert session.prepared_selections == ()


def test_prepare_masked_cnn_rejects_incomplete_model_reference_and_header_hash_mismatch_fails(
    tmp_path: Path,
) -> None:
    session = CompositionSession()
    incomplete = SelectionKey(
        predictor_id=PredictorIdType.MASKED_CNN,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
        model_id="masked_cnn",
        models_root=tmp_path / "models",
    )
    with pytest.raises(
        ValueError,
        match="must provide model_id, model_version and model_hash",
    ):
        session.prepare_key(incomplete)

    models_root = tmp_path / "ref-models"
    build_model_bundle(models_root, method="masked_cnn", version="v1")
    header = build_container_header(
        predictor=PredictorIdType.MASKED_CNN,
        entropy=EntropyBackendIdType.GOLOMB_RICE,
        model_id="masked_cnn",
        model_version="v1",
        model_hash=_MISSING_HASH,
    )
    with pytest.raises(
        ModelArtifactError,
        match="Model bundle hash mismatch for expected reference",
    ):
        session.prepare_for_header(header, models_root=models_root)

    assert session.prepared_selections == ()


def test_prepare_for_header_resolves_masked_cnn_bundle_reference_passes(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    fake_bundle = _fake_bundle()
    load_referenced_bundle = mocker.patch.object(
        composition_module,
        "load_referenced_bundle",
        return_value=fake_bundle,
    )
    models_root = tmp_path / "models"
    header = build_container_header(
        predictor=PredictorIdType.MASKED_CNN,
        entropy=EntropyBackendIdType.GOLOMB_RICE,
        model_id="masked_cnn",
        model_version="v1",
        model_hash=fake_bundle.bundle_hash,
    )
    session = CompositionSession()

    codec = session.prepare_for_header(header, models_root=models_root)

    assert isinstance(codec, Codec)
    assert codec._predictor.predictor_id == "masked_cnn"  # noqa: SLF001
    load_referenced_bundle.assert_called_once_with(
        models_root,
        method="masked_cnn",
        version="v1",
        bundle_hash=fake_bundle.bundle_hash,
    )
    selection = session.prepared_selections[0]
    assert (selection.model_id, selection.model_version, selection.model_hash) == (
        "masked_cnn",
        "v1",
        fake_bundle.bundle_hash,
    )
    assert selection.models_root == models_root
    referenced = session.selection_with_model_reference(selection)
    assert referenced.model_hash == fake_bundle.bundle_hash


def test_prepare_masked_cnn_rejects_feature_contract_mismatch_fails(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    fake_bundle = _fake_bundle(feature_contract_version="v2")
    mocker.patch.object(
        composition_module,
        "load_model_bundle",
        return_value=fake_bundle,
    )
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    session = CompositionSession()

    with pytest.raises(ValueError, match="feature contract version mismatch"):
        session.prepare("masked_cnn", "golomb_rice", models_root=tmp_path)

    construct_codec.assert_not_called()
    assert session.prepared_selections == ()


def test_encode_decode_image_with_masked_cnn_bundle_writes_model_reference_passes(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    fake_bundle = _fake_bundle()
    mocker.patch.object(composition_module, "load_model_bundle", return_value=fake_bundle)
    mocker.patch.object(
        composition_module,
        "load_referenced_bundle",
        return_value=fake_bundle,
    )
    models_root = tmp_path / "models"
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    output = tmp_path / "masked-cnn.mjc"
    second_output = tmp_path / "masked-cnn-second.mjc"
    session = CompositionSession()

    encode_image(
        image,
        output,
        predictor_id="masked_cnn",
        entropy_id="golomb_rice",
        models_root=models_root,
        session=session,
    )
    encode_image(
        image,
        second_output,
        predictor_id="masked_cnn",
        entropy_id="golomb_rice",
        models_root=models_root,
        session=session,
    )
    header, _payload = read_container(output)
    decoded = decode_image(output, models_root=models_root, session=session)

    assert output.read_bytes() == second_output.read_bytes()
    assert header.predictor is PredictorIdType.MASKED_CNN
    assert header.entropy is EntropyBackendIdType.GOLOMB_RICE
    assert (header.model_id, header.model_version, header.model_hash) == (
        "masked_cnn",
        "v1",
        fake_bundle.bundle_hash,
    )
    np.testing.assert_array_equal(decoded, image)


def test_prepare_masked_cnn_missing_torch_raises_models_group_hint_fails(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    def _installed_version(name: str) -> str:
        if name == "torch":
            raise PackageNotFoundError(name)
        return "2.6.0"

    build_model_bundle(tmp_path, method="masked_cnn", version="v1")
    mocker.patch(
        "jpg_compress.format.artifacts.installed_distribution_version",
        side_effect=_installed_version,
    )
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    session = CompositionSession()

    with pytest.raises(ModelArtifactError) as exc_info:
        session.prepare("masked_cnn", "golomb_rice", models_root=tmp_path)

    assert "PyTorch is required" in str(exc_info.value)
    assert "uv sync --group models" in str(exc_info.value)
    construct_codec.assert_not_called()
    assert session.prepared_selections == ()
