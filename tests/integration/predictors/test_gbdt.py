import json
import re
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from jpg_compress.cli.composition import CompositionSession, decode_image, encode_image
from jpg_compress.codecs.codec import Codec
from jpg_compress.contracts import EntropyBackendIdType, PredictorIdType
from jpg_compress.format import (
    ModelArtifactError,
    load_bundle,
    read_container,
    validate_bundle,
)
from jpg_compress.format.artifacts import channel_path, sha256_file
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION, feature_names
from jpg_compress.predictors.gbdt import (
    TREE_STRUCTURE_VERSION,
    GBDTChannelModel,
    GBDTPredictor,
    create_gbdt_predictor,
)
from jpg_compress.training.gbdt import (
    GBDT_EARLY_STOPPING,
    GBDT_LOSS_SQUARED_ERROR,
    GBDT_MAX_BINS,
    GBDT_RANDOM_STATE,
    GBDTBundleProvenance,
    GBDTChannelFit,
    GBDTConfig,
    fit_gbdt_channel,
    gbdt_fixed_settings,
    gbdt_quantization_metadata,
    save_gbdt_bundle,
)
from jpg_compress.utils.pixels import iter_channel_traversal
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_image,
    build_model_bundle,
    build_sample_image,
    build_training_samples,
    write_gbdt_bundle,
)


def _tiny_config() -> GBDTConfig:
    return GBDTConfig(
        loss=GBDT_LOSS_SQUARED_ERROR,
        learning_rate=0.1,
        max_iter=5,
        max_leaf_nodes=4,
        min_samples_leaf=5,
        l2_regularization=0.0,
    )


def _fit_tiny_channel_models(
    image: np.ndarray,
) -> tuple[GBDTConfig, dict[str, GBDTChannelFit]]:
    config = _tiny_config()
    fits: dict[str, GBDTChannelFit] = {}
    for channel in CHANNEL_ORDER:
        features, targets = build_training_samples(image, channel)
        fits[channel] = fit_gbdt_channel(
            features,
            targets,
            channel=channel,
            config=config,
        )
    return config, fits


def _assert_channel_models_equal(left: GBDTChannelModel, right: GBDTChannelModel) -> None:
    assert left.channel == right.channel
    assert int(left.baseline_q8) == int(right.baseline_q8)
    assert left.feature_contract_version == right.feature_contract_version
    assert left.tree_structure_version == right.tree_structure_version
    assert left.threshold_fractional_bits == right.threshold_fractional_bits
    assert left.leaf_fractional_bits == right.leaf_fractional_bits
    assert len(left.trees) == len(right.trees)
    for left_tree, right_tree in zip(left.trees, right.trees, strict=True):
        np.testing.assert_array_equal(left_tree.feature_index, right_tree.feature_index)
        np.testing.assert_array_equal(left_tree.threshold_q16, right_tree.threshold_q16)
        np.testing.assert_array_equal(left_tree.left_child, right_tree.left_child)
        np.testing.assert_array_equal(left_tree.right_child, right_tree.right_child)
        np.testing.assert_array_equal(left_tree.leaf_value_q8, right_tree.leaf_value_q8)
        np.testing.assert_array_equal(left_tree.is_leaf, right_tree.is_leaf)


def _assert_predictions_equal(
    left: GBDTPredictor,
    right: GBDTPredictor,
    image: np.ndarray,
) -> None:
    height, width = int(image.shape[0]), int(image.shape[1])
    for channel_index in range(len(CHANNEL_ORDER)):
        left_plane = left.predict_channel(image, channel_index)
        right_plane = right.predict_channel(image, channel_index)
        np.testing.assert_array_equal(left_plane, right_plane)
        for cursor in iter_channel_traversal(height, width, channel_index):
            _, row, col = cursor
            left_prediction = left.predict(image, cursor)
            right_prediction = right.predict(image, cursor)
            assert right_prediction == left_prediction
            assert 0 <= right_prediction <= 255
            assert int(right_plane[row, col]) == right_prediction


@pytest.mark.integration
def test_gbdt_tiny_fit_save_load_predict_and_composition_resolution_passes(  # noqa: PLR0915 - one scenario pins fit, bundle, roundtrip and composition
    tmp_path: Path,
) -> None:
    image = build_image(height=8, width=8, seed=DEFAULT_SEED)
    config, fits = _fit_tiny_channel_models(image)
    models = {channel: fits[channel].model for channel in CHANNEL_ORDER}
    predictor_before = GBDTPredictor((models["G"], models["R"], models["B"]))
    probe_image = build_sample_image(3, 4, kind="random", seed=DEFAULT_SEED + 5)

    assert any(
        not bool(is_leaf)
        for model in models.values()
        for tree in model.trees
        for is_leaf in tree.is_leaf
    )
    for channel_index, channel in enumerate(CHANNEL_ORDER):
        fit = fits[channel]
        model = fit.model
        feature_count = len(feature_names(channel_index))
        assert isinstance(model, GBDTChannelModel)
        assert model.channel == channel
        assert model.feature_contract_version == FEATURE_CONTRACT_VERSION
        assert model.tree_structure_version == TREE_STRUCTURE_VERSION
        assert len(model.trees) >= 1
        for tree in model.trees:
            assert tree.feature_index.dtype == np.int32
            assert tree.threshold_q16.dtype == np.int64
            assert tree.left_child.dtype == np.int32
            assert tree.right_child.dtype == np.int32
            assert tree.leaf_value_q8.dtype == np.int32
            internal = ~tree.is_leaf
            assert bool(np.all(tree.feature_index[internal] < feature_count))
        assert fit.metadata["channel"] == channel
        assert fit.metadata["predictor"] == "gbdt"
        assert fit.metadata["selected_hyperparameters"] == config.as_metadata()
        assert fit.metadata["fixed_settings"] == gbdt_fixed_settings()
        assert fit.metadata["fixed_settings"]["max_bins"] == GBDT_MAX_BINS == 255
        assert fit.metadata["fixed_settings"]["early_stopping"] is GBDT_EARLY_STOPPING is False
        assert fit.metadata["fixed_settings"]["random_state"] == GBDT_RANDOM_STATE == 42
        assert fit.metadata["quantization"] == gbdt_quantization_metadata()
        assert fit.metadata["feature_contract_version"] == FEATURE_CONTRACT_VERSION
        assert fit.metadata["tree_structure_version"] == TREE_STRUCTURE_VERSION
        assert fit.metadata["threshold_structure_version"] == "v1"
        assert fit.metadata["leaf_structure_version"] == "v1"
        assert fit.metadata["sample_count"] == int(image.shape[0] * image.shape[1])
        assert fit.metadata["tree_count"] == len(model.trees)
        assert fit.metadata["node_count"] == sum(int(tree.is_leaf.shape[0]) for tree in model.trees)
        assert fit.metadata["leaf_count"] == sum(
            int(np.count_nonzero(tree.is_leaf)) for tree in model.trees
        )
        assert fit.metadata["baseline_q8"] == int(model.baseline_q8)

    models_root = tmp_path / "models"
    metadata = save_gbdt_bundle(
        models_root,
        models,
        version="v1",
        provenance=GBDTBundleProvenance(
            dataset_files=("01.png",),
            seed=42,
            split={"rule": "tiny-synthetic"},
            tuning={"selected_hyperparameters": config.as_metadata()},
            architecture={"type": "gbdt"},
        ),
    )
    bundle_dir = models_root / "gbdt" / "v1"
    assert {path.name for path in bundle_dir.iterdir()} == {
        "G.joblib",
        "R.joblib",
        "B.joblib",
        "metadata.json",
    }
    assert metadata.predictor is PredictorIdType.GBDT
    assert metadata.version == "v1"
    assert metadata.seed == 42
    assert metadata.dataset_files == ["01.png"]
    assert metadata.split == {"rule": "tiny-synthetic"}
    assert metadata.tuning == {"selected_hyperparameters": config.as_metadata()}
    assert metadata.quantization == gbdt_quantization_metadata()
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["type"] == "gbdt"
    architecture_channels = cast(dict[str, dict[str, object]], metadata.architecture["channels"])
    for channel_index, channel in enumerate(CHANNEL_ORDER):
        assert architecture_channels[channel]["feature_count"] == len(feature_names(channel_index))
        assert architecture_channels[channel]["baseline_q8"] == int(models[channel].baseline_q8)
        assert architecture_channels[channel]["tree_count"] == len(models[channel].trees)
        entry = metadata.channels[channel]
        assert entry.filename == f"{channel}.joblib"
        assert entry.sha256 == sha256_file(channel_path(bundle_dir, channel, "gbdt"))
    assert validate_bundle(bundle_dir, expected_method="gbdt", expected_version="v1") == metadata
    loaded_bundle = load_bundle(bundle_dir)
    assert loaded_bundle.bundle_hash == metadata.bundle_hash
    for channel in CHANNEL_ORDER:
        loaded_artifact = cast(GBDTChannelModel, loaded_bundle.channel(channel))
        assert isinstance(loaded_artifact, GBDTChannelModel)
        _assert_channel_models_equal(loaded_artifact, models[channel])
    predictor_after = create_gbdt_predictor(bundle=loaded_bundle)
    _assert_predictions_equal(predictor_before, predictor_after, probe_image)

    session = CompositionSession()
    codec = session.prepare("gbdt", "golomb_rice", model=bundle_dir)
    assert isinstance(codec, Codec)
    assert codec._predictor.predictor_id == "gbdt"  # noqa: SLF001
    selection = session.prepared_selections[0]
    referenced = session.selection_with_model_reference(selection)
    assert (referenced.model_id, referenced.model_version, referenced.model_hash) == (
        "gbdt",
        "v1",
        metadata.bundle_hash,
    )
    rooted_codec = session.prepare("gbdt", "golomb_rice", models_root=models_root)
    assert isinstance(rooted_codec, Codec)
    assert rooted_codec._predictor.predictor_id == "gbdt"  # noqa: SLF001


@pytest.mark.integration
def test_gbdt_golomb_rice_container_roundtrip_with_tiny_bundle_is_lossless_passes(
    tmp_path: Path,
) -> None:
    training_image = build_image(height=6, width=6, seed=DEFAULT_SEED + 7)
    _, fits = _fit_tiny_channel_models(training_image)
    models = {channel: fits[channel].model for channel in CHANNEL_ORDER}
    models_root = tmp_path / "models"
    metadata = save_gbdt_bundle(models_root, models, version="v1")
    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 3)
    container = tmp_path / "gbdt.mjc"
    session = CompositionSession()

    encode_image(
        image,
        container,
        predictor_id="gbdt",
        entropy_id="golomb_rice",
        models_root=models_root,
        session=session,
    )

    header, payload = read_container(container)
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (5, 4, 3, 8)
    assert header.predictor is PredictorIdType.GBDT
    assert header.entropy is EntropyBackendIdType.GOLOMB_RICE
    assert (header.model_id, header.model_version, header.model_hash) == (
        "gbdt",
        "v1",
        metadata.bundle_hash,
    )
    assert header.payload_length == len(payload) > 0
    assert header.coder_metadata_length == len(header.coder_metadata) > 0
    coder_metadata = json.loads(header.coder_metadata.decode("utf-8"))
    assert coder_metadata["backend_id"] == "golomb_rice"
    assert container.stat().st_size == len(container.read_bytes())

    decoded = decode_image(container, models_root=models_root, session=session)
    np.testing.assert_array_equal(decoded, image)

    second_container = tmp_path / "gbdt-second.mjc"
    encode_image(
        image,
        second_container,
        predictor_id="gbdt",
        entropy_id="golomb_rice",
        models_root=models_root,
    )
    assert second_container.read_bytes() == container.read_bytes()


@pytest.mark.parametrize(
    ("mismatch", "fragment"),
    [
        ("channel_hash", "Channel artifact checksum mismatch for G (G.joblib)"),
        ("bundle_hash", "Model bundle hash mismatch"),
        ("missing_channel", "missing required file(s): R.joblib"),
        ("extra_channel", "unexpected/extraneous file(s): X.joblib"),
        ("schema_version", "Unsupported model bundle metadata schema_version"),
        ("library_version", "Model bundle library version mismatch for 'joblib'"),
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
@pytest.mark.integration
def test_gbdt_composition_rejects_invalid_bundle_variants_fails(
    tmp_path: Path,
    mismatch: str,
    fragment: str,
) -> None:
    models_root = tmp_path / mismatch
    build_model_bundle(models_root, method="gbdt", mismatch=mismatch)
    session = CompositionSession()

    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        session.prepare("gbdt", "golomb_rice", models_root=models_root)

    assert session.prepared_selections == ()


@pytest.mark.integration
def test_gbdt_composition_rejects_wrong_method_version_and_missing_bundle_fails(
    tmp_path: Path,
) -> None:
    linear_bundle = build_model_bundle(tmp_path / "linear", method="linear", version="v1")
    versioned_bundle, _ = write_gbdt_bundle(tmp_path / "versioned", version="v2")
    session = CompositionSession()

    with pytest.raises(ModelArtifactError, match="Model reference method mismatch"):
        session.prepare("gbdt", "golomb_rice", model=linear_bundle)
    with pytest.raises(ModelArtifactError, match="Model reference version mismatch"):
        session.prepare("gbdt", "golomb_rice", model=versioned_bundle)
    with pytest.raises(ModelArtifactError, match="Model bundle directory does not exist"):
        session.prepare("gbdt", "golomb_rice", models_root=tmp_path / "absent")

    assert session.prepared_selections == ()
