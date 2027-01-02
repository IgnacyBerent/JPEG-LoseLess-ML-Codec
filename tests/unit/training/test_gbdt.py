from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.format import load_bundle, validate_bundle
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    channel_path,
    compute_bundle_hash,
    load_channel_artifact,
    sha256_file,
)
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION, feature_names
from jpg_compress.predictors.gbdt import (
    LEAF_STRUCTURE_VERSION,
    Q8_FRACTIONAL_BITS,
    Q8_STORAGE_BITS,
    QUANTIZATION_FORMAT,
    THRESHOLD_FORMAT,
    THRESHOLD_FRACTIONAL_BITS,
    THRESHOLD_STORAGE_BITS,
    THRESHOLD_STRUCTURE_VERSION,
    TREE_STRUCTURE_VERSION,
    GBDTChannelModel,
)
from jpg_compress.training import gbdt as training_gbdt
from jpg_compress.training.gbdt import (
    GBDT_EARLY_STOPPING,
    GBDT_L2_REGULARIZATIONS,
    GBDT_LEARNING_RATES,
    GBDT_LOSS_ABSOLUTE_ERROR,
    GBDT_LOSS_SQUARED_ERROR,
    GBDT_LOSSES,
    GBDT_MAX_BINS,
    GBDT_MAX_ITERS,
    GBDT_MAX_LEAF_NODES_VALUES,
    GBDT_MIN_SAMPLES_LEAF,
    GBDT_RANDOM_STATE,
    QUANTIZATION_METADATA_FORMAT,
    TRAINING_SEED,
    GBDTBundleProvenance,
    GBDTConfig,
    build_gbdt_estimator,
    enumerate_gbdt_configs,
    extract_gbdt_channel_model,
    extract_gbdt_trees,
    fit_gbdt_channel,
    fit_gbdt_estimator,
    gbdt_fixed_settings,
    gbdt_quantization_metadata,
    quantize_q8,
    quantize_threshold_q16,
    save_gbdt_bundle,
)
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_gbdt_channel_models,
    build_image,
    build_training_samples,
)

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_NODE_DTYPE = np.dtype(
    [
        ("value", np.float64),
        ("feature_idx", np.int64),
        ("num_threshold", np.float64),
        ("left", np.int64),
        ("right", np.int64),
        ("is_leaf", np.uint8),
        ("is_categorical", np.uint8),
    ]
)


def _config(**overrides: Any) -> GBDTConfig:
    base: dict[str, Any] = {
        "loss": GBDT_LOSS_SQUARED_ERROR,
        "learning_rate": 0.1,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": GBDT_MIN_SAMPLES_LEAF,
        "l2_regularization": 0.0,
        "max_bins": GBDT_MAX_BINS,
        "early_stopping": GBDT_EARLY_STOPPING,
        "random_state": GBDT_RANDOM_STATE,
    }
    base.update(overrides)
    return GBDTConfig(**base)


def _node_table(rows: list[tuple[object, ...]]) -> np.ndarray:
    table = np.zeros(len(rows), dtype=_NODE_DTYPE)
    for index, row in enumerate(rows):
        for field, value in zip(_NODE_DTYPE.names or (), row, strict=True):
            table[field][index] = value
    return table


def _fake_estimator(
    tree_tables: list[np.ndarray],
    *,
    baseline: np.ndarray,
) -> Any:
    predictors = [[SimpleNamespace(nodes=table)] for table in tree_tables]
    return SimpleNamespace(
        n_trees_per_iteration_=1,
        _predictors=predictors,
        _baseline_prediction=baseline,
    )


def _split_rows(
    *,
    feature_idx: int = 11,
    num_threshold: float = 2.5,
    left_value: float = 0.5,
    right_value: float = -1.25,
) -> list[tuple[object, ...]]:
    return [
        (0.0, feature_idx, num_threshold, 1, 2, 0, 0),
        (left_value, -1, 0.0, 0, 0, 1, 0),
        (right_value, -1, 0.0, 0, 0, 1, 0),
    ]


def _assert_loaded_model_matches(loaded: GBDTChannelModel, original: GBDTChannelModel) -> None:
    assert loaded.channel == original.channel
    assert int(loaded.baseline_q8) == int(original.baseline_q8)
    assert len(loaded.trees) == len(original.trees)
    for loaded_tree, original_tree in zip(loaded.trees, original.trees, strict=True):
        np.testing.assert_array_equal(loaded_tree.feature_index, original_tree.feature_index)
        np.testing.assert_array_equal(loaded_tree.threshold_q16, original_tree.threshold_q16)
        np.testing.assert_array_equal(loaded_tree.left_child, original_tree.left_child)
        np.testing.assert_array_equal(loaded_tree.right_child, original_tree.right_child)
        np.testing.assert_array_equal(loaded_tree.leaf_value_q8, original_tree.leaf_value_q8)
        np.testing.assert_array_equal(loaded_tree.is_leaf, original_tree.is_leaf)


def test_gbdt_grid_constants_and_32_configurations_are_enumerable_and_unique_passes() -> None:
    configs = enumerate_gbdt_configs()
    expected_dimensions = {
        (loss, learning_rate, max_iter, max_leaf_nodes, l2_regularization)
        for loss in (GBDT_LOSS_SQUARED_ERROR, GBDT_LOSS_ABSOLUTE_ERROR)
        for learning_rate in (0.05, 0.1)
        for max_iter in (150, 300)
        for max_leaf_nodes in (31, 63)
        for l2_regularization in (0.0, 0.1)
    }

    assert TRAINING_SEED == 42
    assert GBDT_MAX_BINS == 255
    assert GBDT_EARLY_STOPPING is False
    assert GBDT_RANDOM_STATE == 42
    assert GBDT_MIN_SAMPLES_LEAF == 50
    assert GBDT_LOSSES == ("squared_error", "absolute_error")
    assert GBDT_LEARNING_RATES == (0.05, 0.1)
    assert GBDT_MAX_ITERS == (150, 300)
    assert GBDT_MAX_LEAF_NODES_VALUES == (31, 63)
    assert GBDT_L2_REGULARIZATIONS == (0.0, 0.1)
    assert gbdt_fixed_settings() == {
        "max_bins": 255,
        "early_stopping": False,
        "random_state": 42,
        "min_samples_leaf": 50,
    }
    assert len(configs) == 32
    assert len(set(configs)) == 32
    actual_dimensions = {
        (
            config.loss,
            config.learning_rate,
            config.max_iter,
            config.max_leaf_nodes,
            config.l2_regularization,
        )
        for config in configs
    }
    assert actual_dimensions == expected_dimensions
    assert all(config.min_samples_leaf == 50 for config in configs)
    assert all(config.max_bins == 255 for config in configs)
    assert all(config.early_stopping is False for config in configs)
    assert all(config.random_state == 42 for config in configs)


def test_gbdt_metadata_helpers_are_deterministic_and_complete_passes() -> None:
    config = enumerate_gbdt_configs()[0]
    metadata = config.as_metadata()

    assert metadata == {
        "loss": GBDT_LOSS_SQUARED_ERROR,
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 50,
        "l2_regularization": 0.0,
        "max_bins": 255,
        "early_stopping": False,
        "random_state": 42,
    }
    assert QUANTIZATION_METADATA_FORMAT == QUANTIZATION_FORMAT == "q8"
    assert Q8_FRACTIONAL_BITS == 8
    assert Q8_STORAGE_BITS == 32
    assert THRESHOLD_FORMAT == "q16.16"
    assert THRESHOLD_FRACTIONAL_BITS == 16
    assert THRESHOLD_STORAGE_BITS == 64
    assert TREE_STRUCTURE_VERSION == "v1"
    assert THRESHOLD_STRUCTURE_VERSION == "v1"
    assert LEAF_STRUCTURE_VERSION == "v1"
    quantization = gbdt_quantization_metadata()
    assert quantization == {
        "format": "q8",
        "fractional_bits": 8,
        "storage_bits": 32,
        "leaf_dtype": "int32",
        "baseline_dtype": "int32",
        "baseline_fractional_bits": 8,
        "accumulator": "int64",
        "rounding": "round-half-away-from-zero",
        "saturation": "signed_int32",
        "prediction_rounding": "round-half-away-from-zero",
        "threshold_format": "q16.16",
        "threshold_fractional_bits": 16,
        "threshold_storage_bits": 64,
        "threshold_rounding": "floor_toward_negative_infinity",
        "threshold_comparison": "left when (feature << 16) <= threshold_q16",
        "tie_behavior": "left",
        "threshold_structure_version": "v1",
        "leaf_structure_version": "v1",
    }
    mutated = gbdt_quantization_metadata()
    mutated["format"] = "changed"
    assert gbdt_quantization_metadata() == quantization


def test_build_gbdt_estimator_accepts_all_32_grid_configurations_with_fixed_settings_passes() -> (
    None
):
    configs = enumerate_gbdt_configs()

    assert len(configs) == 32
    for config in configs:
        estimator = build_gbdt_estimator(config)
        params = estimator.get_params()
        assert params["loss"] == config.loss
        assert params["learning_rate"] == config.learning_rate
        assert params["max_iter"] == config.max_iter
        assert params["max_leaf_nodes"] == config.max_leaf_nodes
        assert params["min_samples_leaf"] == 50
        assert params["l2_regularization"] == config.l2_regularization
        assert params["max_bins"] == 255
        assert params["early_stopping"] is False
        assert params["random_state"] == 42


@pytest.mark.parametrize(
    ("overrides", "error", "fragment"),
    [
        ({"loss": "huber"}, ValueError, "Unsupported GBDT loss"),
        ({"learning_rate": 0.0}, ValueError, "learning rate must be finite and positive"),
        ({"learning_rate": -0.1}, ValueError, "learning rate must be finite and positive"),
        ({"learning_rate": float("nan")}, ValueError, "learning rate must be finite and positive"),
        ({"learning_rate": float("inf")}, ValueError, "learning rate must be finite and positive"),
        ({"max_iter": 0}, ValueError, "max_iter must be a positive integer"),
        ({"max_iter": True}, ValueError, "max_iter must be a positive integer"),
        ({"max_leaf_nodes": 0}, ValueError, "max_leaf_nodes must be a positive integer"),
        ({"max_leaf_nodes": True}, ValueError, "max_leaf_nodes must be a positive integer"),
        ({"min_samples_leaf": 0}, ValueError, "min_samples_leaf must be a positive integer"),
        ({"min_samples_leaf": True}, ValueError, "min_samples_leaf must be a positive integer"),
        ({"l2_regularization": -0.1}, ValueError, "L2 regularization must be finite"),
        ({"l2_regularization": float("nan")}, ValueError, "L2 regularization must be finite"),
        ({"max_bins": 1}, ValueError, r"max_bins must be an integer in \[2, 255\]"),
        ({"max_bins": 256}, ValueError, r"max_bins must be an integer in \[2, 255\]"),
        ({"max_bins": True}, ValueError, r"max_bins must be an integer in \[2, 255\]"),
        ({"early_stopping": 1}, TypeError, "early_stopping must be a boolean"),
        ({"random_state": True}, TypeError, "random_state must be an integer"),
        ({"random_state": "42"}, TypeError, "random_state must be an integer"),
    ],
    ids=[
        "loss",
        "learning-rate-zero",
        "learning-rate-negative",
        "learning-rate-nan",
        "learning-rate-inf",
        "max-iter-zero",
        "max-iter-bool",
        "max-leaf-zero",
        "max-leaf-bool",
        "min-leaf-zero",
        "min-leaf-bool",
        "l2-negative",
        "l2-nan",
        "max-bins-low",
        "max-bins-high",
        "max-bins-bool",
        "early-stopping-type",
        "random-state-bool",
        "random-state-string",
    ],
)
def test_gbdt_config_validation_rejects_invalid_parameters_fails(
    overrides: dict[str, Any],
    error: type[Exception],
    fragment: str,
) -> None:
    with pytest.raises(error, match=fragment):
        _config(**overrides)


def test_quantize_q8_rounds_half_away_and_saturates_signed_int32_passes() -> None:
    cases = (
        (0.0, 0),
        (1.0, 256),
        (-1.0, -256),
        (0.5, 128),
        (-0.5, -128),
        (1 / 512, 1),
        (-1 / 512, -1),
        (3 / 512, 2),
        (-3 / 512, -2),
        (1 / 3, 85),
        (-1 / 3, -85),
        (10_000_000.0, _INT32_MAX),
        (-10_000_000.0, _INT32_MIN),
    )
    for value, expected in cases:
        quantized = quantize_q8(value)
        assert type(quantized) is int
        assert quantized == expected
        assert _INT32_MIN <= quantized <= _INT32_MAX

    for non_finite in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="Cannot quantize non-finite value"):
            quantize_q8(non_finite)


def test_quantize_threshold_q16_floors_toward_negative_infinity_passes() -> None:
    cases = (
        (0.0, 0),
        (1.0, 65536),
        (-1.0, -65536),
        (0.5, 32768),
        (-0.5, -32768),
        (1 / 3, 21845),
        (-1 / 3, -21846),
        (3.9, 255590),
        (-3.9, -255591),
    )
    for value, expected in cases:
        quantized = quantize_threshold_q16(value)
        assert type(quantized) is int
        assert quantized == expected

    for threshold in (0.0, 0.5, -0.5, 1 / 3, -1 / 3, 2.5, -2.5, 255.0, -1.0001):
        threshold_q16 = quantize_threshold_q16(threshold)
        for feature in range(-3, 258):
            assert (feature <= threshold) == ((feature << 16) <= threshold_q16)

    for non_finite in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="Cannot quantize non-finite threshold"):
            quantize_threshold_q16(non_finite)
    with pytest.raises(OverflowError, match="outside signed int64 range"):
        quantize_threshold_q16(2.0**50)


def test_extract_gbdt_trees_and_channel_model_quantize_node_tables_passes() -> None:
    split_table = _node_table(_split_rows())
    leaf_table = _node_table([(-0.5, -1, 0.0, 0, 0, 1, 0)])
    estimator = _fake_estimator(
        [split_table, leaf_table],
        baseline=np.array([[1 / 3]], dtype=np.float64),
    )

    trees = extract_gbdt_trees(cast(Any, estimator))
    model = extract_gbdt_channel_model(cast(Any, estimator), channel="B")

    assert len(trees) == 2
    root = trees[0]
    assert root.is_leaf.dtype == np.bool_
    assert root.feature_index.dtype == np.int32
    assert root.threshold_q16.dtype == np.int64
    assert root.left_child.dtype == np.int32
    assert root.right_child.dtype == np.int32
    assert root.leaf_value_q8.dtype == np.int32
    np.testing.assert_array_equal(root.is_leaf, np.array([False, True, True]))
    np.testing.assert_array_equal(root.feature_index, np.array([11, 0, 0], dtype=np.int32))
    np.testing.assert_array_equal(root.threshold_q16, np.array([163840, 0, 0], dtype=np.int64))
    np.testing.assert_array_equal(root.leaf_value_q8, np.array([0, 128, -320], dtype=np.int32))
    np.testing.assert_array_equal(trees[1].leaf_value_q8, np.array([-128], dtype=np.int32))
    assert model.channel == "B"
    assert isinstance(model.baseline_q8, np.int32)
    assert int(model.baseline_q8) == 85
    assert model.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert model.tree_structure_version == TREE_STRUCTURE_VERSION
    assert model.threshold_fractional_bits == THRESHOLD_FRACTIONAL_BITS
    assert model.leaf_fractional_bits == Q8_FRACTIONAL_BITS
    assert len(model.trees) == 2


def test_extract_gbdt_trees_rejects_malformed_estimators_fails() -> None:
    with pytest.raises(ValueError, match="Unsupported channel"):
        extract_gbdt_channel_model(cast(Any, object()), channel="X")
    with pytest.raises(TypeError, match=r"missing its serialized tree predictors"):
        extract_gbdt_trees(cast(Any, SimpleNamespace(n_trees_per_iteration_=1, _predictors=None)))
    with pytest.raises(ValueError, match="requires one tree per boosting iteration"):
        extract_gbdt_trees(
            cast(
                Any,
                SimpleNamespace(
                    n_trees_per_iteration_=2,
                    _predictors=[[SimpleNamespace(nodes=_node_table(_split_rows()))]],
                ),
            )
        )
    with pytest.raises(ValueError, match="contains no trees"):
        extract_gbdt_trees(cast(Any, SimpleNamespace(n_trees_per_iteration_=1, _predictors=[])))
    with pytest.raises(ValueError, match="exactly one tree per boosting iteration"):
        extract_gbdt_trees(
            cast(
                Any,
                SimpleNamespace(
                    n_trees_per_iteration_=1,
                    _predictors=[
                        [
                            SimpleNamespace(nodes=_node_table(_split_rows())),
                            SimpleNamespace(nodes=_node_table([(0.0, -1, 0.0, 0, 0, 1, 0)])),
                        ]
                    ],
                ),
            )
        )
    with pytest.raises(ValueError, match="missing a non-empty node table"):
        extract_gbdt_trees(
            cast(
                Any,
                SimpleNamespace(
                    n_trees_per_iteration_=1,
                    _predictors=[[SimpleNamespace(nodes=np.zeros((0,), dtype=_NODE_DTYPE))]],
                ),
            )
        )
    with pytest.raises(ValueError, match="missing fields"):
        extract_gbdt_trees(
            cast(
                Any,
                SimpleNamespace(
                    n_trees_per_iteration_=1,
                    _predictors=[
                        [SimpleNamespace(nodes=np.zeros((1,), dtype=[("value", np.float64)]))]
                    ],
                ),
            )
        )
    with pytest.raises(ValueError, match="does not support categorical splits"):
        extract_gbdt_trees(
            cast(
                Any,
                _fake_estimator(
                    [_node_table([(0.0, 11, 2.5, 1, 2, 0, 1)])],
                    baseline=np.array([[0.0]]),
                ),
            )
        )
    with pytest.raises(ValueError, match="negative feature index"):
        extract_gbdt_trees(
            cast(
                Any,
                _fake_estimator(
                    [_node_table([(0.0, -1, 2.5, 1, 2, 0, 0)])],
                    baseline=np.array([[0.0]]),
                ),
            )
        )
    predictors = [[SimpleNamespace(nodes=_node_table(_split_rows()))]]
    with pytest.raises(ValueError, match="missing its initial prediction"):
        extract_gbdt_channel_model(
            cast(Any, SimpleNamespace(_predictors=predictors)),
            channel="G",
        )
    with pytest.raises(ValueError, match="exactly one value"):
        extract_gbdt_channel_model(
            cast(
                Any,
                SimpleNamespace(
                    _predictors=predictors,
                    _baseline_prediction=np.array([[0.0], [1.0]]),
                ),
            ),
            channel="G",
        )


def test_fit_gbdt_channel_extracts_quantized_model_and_metadata_with_fake_estimator_passes(
    mocker: MockerFixture,
) -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    features, targets = build_training_samples(image, "G")
    config = enumerate_gbdt_configs()[0]
    estimator = _fake_estimator(
        [_node_table(_split_rows())],
        baseline=np.array([[0.25]], dtype=np.float64),
    )
    fit_estimator = mocker.patch.object(
        training_gbdt,
        "_fit_estimator",
        return_value=estimator,
    )

    fit = fit_gbdt_channel(features, targets, channel="G", config=config)

    fit_estimator.assert_called_once()
    call = fit_estimator.call_args
    assert call.args[0].dtype == np.int64
    assert call.args[1].dtype == np.int64
    assert call.args[2] == config
    assert isinstance(fit.model, GBDTChannelModel)
    assert fit.model.channel == "G"
    assert int(fit.model.baseline_q8) == 64
    assert len(fit.model.trees) == 1
    assert fit.metadata == {
        "channel": "G",
        "predictor": "gbdt",
        "selected_hyperparameters": config.as_metadata(),
        "fixed_settings": gbdt_fixed_settings(),
        "quantization": gbdt_quantization_metadata(),
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "tree_structure_version": TREE_STRUCTURE_VERSION,
        "threshold_structure_version": THRESHOLD_STRUCTURE_VERSION,
        "leaf_structure_version": LEAF_STRUCTURE_VERSION,
        "sample_count": int(features.shape[0]),
        "tree_count": 1,
        "node_count": 3,
        "leaf_count": 2,
        "baseline_q8": 64,
    }


def test_fit_gbdt_helpers_validate_inputs_before_fitting_fails() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    features, targets = build_training_samples(image, "G")
    config = _config()
    with pytest.raises(ValueError, match="Unsupported channel"):
        fit_gbdt_channel(features, targets, channel="X", config=config)
    with pytest.raises(TypeError, match=r"features must be a numpy\.ndarray"):
        fit_gbdt_channel(cast(np.ndarray, features.tolist()), targets, channel="G", config=config)
    with pytest.raises(ValueError, match="features must be 2-D"):
        fit_gbdt_channel(features.reshape(-1), targets, channel="G", config=config)
    with pytest.raises(TypeError, match="integer dtype"):
        fit_gbdt_channel(features.astype(np.float64), targets, channel="G", config=config)
    with pytest.raises(ValueError, match="at least one sample"):
        fit_gbdt_channel(
            np.zeros((0, features.shape[1]), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="Feature matrix has"):
        fit_gbdt_channel(features[:, :-1], targets, channel="G", config=config)
    with pytest.raises(ValueError, match="expected 13 for the selected channel"):
        fit_gbdt_channel(features, targets, channel="R", config=config)
    with pytest.raises(TypeError, match=r"targets must be a numpy\.ndarray"):
        fit_gbdt_channel(
            features,
            cast(np.ndarray, targets.tolist()),
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="targets must be 1-D"):
        fit_gbdt_channel(features, targets.reshape(-1, 1), channel="G", config=config)
    with pytest.raises(TypeError, match="integer dtype"):
        fit_gbdt_channel(features, targets.astype(np.float64), channel="G", config=config)
    with pytest.raises(ValueError, match="Target count"):
        fit_gbdt_channel(features, targets[:-1], channel="G", config=config)
    with pytest.raises(TypeError, match="config must be a GBDTConfig"):
        fit_gbdt_channel(features, targets, channel="G", config=cast(GBDTConfig, object()))
    with pytest.raises(TypeError, match="config must be a GBDTConfig"):
        fit_gbdt_estimator(features, targets, cast(GBDTConfig, object()))
    with pytest.raises(ValueError, match="features must be 2-D"):
        fit_gbdt_estimator(features.reshape(-1), targets, config)
    with pytest.raises(ValueError, match="Target count"):
        fit_gbdt_estimator(features, targets[:-1], config)
    with pytest.raises(TypeError, match="config must be a GBDTConfig"):
        build_gbdt_estimator(cast(GBDTConfig, object()))


def test_save_gbdt_bundle_writes_validated_per_channel_joblib_artifacts_and_metadata_passes(
    tmp_path: Path,
) -> None:
    models = build_gbdt_channel_models()
    config = enumerate_gbdt_configs()[0]
    provenance = GBDTBundleProvenance(
        dataset_files=("01.png", "02.png"),
        seed=42,
        split={"rule": "per_image_pixels", "train_fraction": 0.9},
        tuning={"selected_hyperparameters": config.as_metadata()},
        architecture={"type": "gbdt"},
    )

    metadata = save_gbdt_bundle(
        tmp_path / "models",
        models,
        version="v2",
        provenance=provenance,
    )

    bundle_dir = tmp_path / "models" / "gbdt" / "v2"
    assert {path.name for path in bundle_dir.iterdir()} == {
        "G.joblib",
        "R.joblib",
        "B.joblib",
        "metadata.json",
    }
    assert metadata.version == "v2"
    assert metadata.predictor.value == "gbdt"
    assert metadata.dataset_files == ["01.png", "02.png"]
    assert metadata.seed == 42
    assert metadata.split == {"rule": "per_image_pixels", "train_fraction": 0.9}
    assert metadata.tuning == {"selected_hyperparameters": config.as_metadata()}
    assert metadata.quantization == gbdt_quantization_metadata()
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["type"] == "gbdt"
    assert metadata.architecture["fixed_settings"] == gbdt_fixed_settings()
    architecture_channels = cast(dict[str, dict[str, object]], metadata.architecture["channels"])
    assert set(architecture_channels) == set(CHANNEL_ORDER)
    for channel in CHANNEL_ORDER:
        model = models[channel]
        channel_arch = architecture_channels[channel]
        assert channel_arch["feature_count"] == len(feature_names(CHANNEL_ORDER.index(channel)))
        assert channel_arch["baseline_q8"] == int(model.baseline_q8)
        assert channel_arch["tree_count"] == len(model.trees)
        assert channel_arch["node_count"] == sum(int(tree.is_leaf.shape[0]) for tree in model.trees)
        assert channel_arch["leaf_count"] == sum(
            int(np.count_nonzero(tree.is_leaf)) for tree in model.trees
        )
        entry = metadata.channels[channel]
        assert entry.filename == f"{channel}.joblib"
        assert entry.sha256 == sha256_file(channel_path(bundle_dir, channel, "gbdt"))
    assert metadata.bundle_hash == compute_bundle_hash(
        method="gbdt",
        version="v2",
        schema_version=1,
        channels=metadata.channels,
    )
    assert validate_bundle(bundle_dir, expected_method="gbdt", expected_version="v2") == metadata
    loaded = load_bundle(bundle_dir)
    assert loaded.bundle_hash == metadata.bundle_hash
    for channel in CHANNEL_ORDER:
        loaded_artifact = cast(GBDTChannelModel, loaded.channel(channel))
        assert isinstance(loaded_artifact, GBDTChannelModel)
        _assert_loaded_model_matches(loaded_artifact, models[channel])
        standalone = cast(
            GBDTChannelModel,
            load_channel_artifact(bundle_dir, channel, "gbdt"),
        )
        assert isinstance(standalone, GBDTChannelModel)
        _assert_loaded_model_matches(standalone, models[channel])
    assert not np.array_equal(
        models["G"].trees[0].feature_index,
        models["R"].trees[0].feature_index,
    )
    assert not np.array_equal(
        models["R"].trees[0].feature_index,
        models["B"].trees[0].feature_index,
    )


def test_save_gbdt_bundle_default_version_and_empty_provenance_passes(tmp_path: Path) -> None:
    models = build_gbdt_channel_models()
    metadata = save_gbdt_bundle(tmp_path / "models", models)

    assert metadata.version == DEFAULT_VERSION == "v1"
    assert metadata.dataset_files == []
    assert metadata.seed == TRAINING_SEED
    assert metadata.split == {}
    assert metadata.tuning == {}
    assert metadata.architecture["type"] == "gbdt"
    assert (tmp_path / "models" / "gbdt" / "v1" / "metadata.json").is_file()


def test_save_gbdt_bundle_rejects_invalid_channel_mappings_fails(tmp_path: Path) -> None:
    models = build_gbdt_channel_models()
    with pytest.raises(ValueError, match="exactly channels G, R and B"):
        save_gbdt_bundle(tmp_path / "bad-missing", {"G": models["G"], "R": models["R"]})
    with pytest.raises(ValueError, match="exactly channels G, R and B"):
        save_gbdt_bundle(tmp_path / "bad-extra", {**models, "X": models["G"]})
    with pytest.raises(TypeError, match="must be a GBDTChannelModel"):
        save_gbdt_bundle(
            tmp_path / "bad-type",
            cast(dict[str, GBDTChannelModel], {**models, "B": object()}),
        )
    with pytest.raises(ValueError, match="Channel 'R' mapping contains a model for channel 'G'"):
        save_gbdt_bundle(
            tmp_path / "bad-channel",
            {"G": models["G"], "R": models["G"], "B": models["B"]},
        )
