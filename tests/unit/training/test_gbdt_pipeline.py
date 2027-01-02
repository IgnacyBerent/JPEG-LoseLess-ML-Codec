from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Any, cast
from unittest.mock import call

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.entropy.context import (
    CONTEXT_COUNT,
    CONTEXT_MODEL_ID,
    compute_context_plane,
)
from jpg_compress.format import load_bundle, validate_bundle
from jpg_compress.format.artifacts import compute_bundle_hash, sha256_file
from jpg_compress.predictors.features import (
    FEATURE_CONTRACT_VERSION,
    extract_feature_plane,
    extract_target_plane,
    feature_names,
)
from jpg_compress.predictors.gbdt import (
    LEAF_STRUCTURE_VERSION,
    THRESHOLD_STRUCTURE_VERSION,
    TREE_STRUCTURE_VERSION,
    GBDTChannelModel,
    GBDTPredictor,
)
from jpg_compress.predictors.registry import GBDT_ID
from jpg_compress.training import gbdt_pipeline as pipeline_module
from jpg_compress.training.dataset import DatasetImage
from jpg_compress.training.gbdt import (
    TRAINING_SEED,
    GBDTChannelFit,
    GBDTConfig,
    enumerate_gbdt_configs,
    gbdt_fixed_settings,
    gbdt_quantization_metadata,
)
from jpg_compress.training.gbdt_pipeline import (
    _assemble_grid_results,
    _evaluate_channel_predictions,
    _evaluate_grid_channels,
    _predict_from_features,
    _prepare_channel_tuning_data,
    _resolve_configs,
    _sample_gbdt_indices,
)
from jpg_compress.training.metrics import (
    ChannelValidationMetrics,
    GridConfigResult,
    ValidationMetrics,
    conditional_residual_entropy,
    mean_absolute_error,
    select_best_grid_result,
)
from jpg_compress.training.pipeline import PRIMARY_METRIC_ID, TIE_BREAKER_ORDER
from jpg_compress.training.split import (
    GBDT_REFIT_MAX_PIXELS_PER_CHANNEL,
    GBDT_REFIT_RNG_DESCRIPTION,
    GBDT_REFIT_SAMPLING_RULE,
    GBDT_TUNING_MAX_PIXELS_PER_CHANNEL,
    GBDT_TUNING_RNG_DESCRIPTION,
    GBDT_TUNING_SAMPLING_RULE,
    SPLIT_RNG_DESCRIPTION,
    SPLIT_RULE_DESCRIPTION,
    SPLIT_TRAIN_FRACTION,
    SPLIT_VALIDATION_FRACTION,
    build_dataset_splits,
    gbdt_sample_stream,
    sample_uniform_indices,
)
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_gbdt_channel_models,
    build_image,
)


def _config(
    *,
    loss: str = "squared_error",
    learning_rate: float = 0.1,
    max_iter: int = 150,
    max_leaf_nodes: int = 31,
    l2_regularization: float = 0.0,
) -> GBDTConfig:
    return GBDTConfig(
        loss=loss,
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2_regularization,
    )


def _dataset(
    *,
    count: int = 24,
    height: int = 2,
    width: int = 3,
    seed: int = DEFAULT_SEED,
) -> tuple[DatasetImage, ...]:
    return tuple(
        DatasetImage(
            filename=f"{index + 1:02d}.png",
            image=build_image(height=height, width=width, seed=seed + index),
        )
        for index in range(count)
    )


def _expected_full_samples(
    images: tuple[DatasetImage, ...],
    channel_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    feature_count = len(feature_names(channel_index))
    feature_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    for image in images:
        feature_parts.append(
            extract_feature_plane(image.image, channel_index, bit_depth=8).reshape(
                -1, feature_count
            )
        )
        target_parts.append(
            extract_target_plane(image.image, channel_index, bit_depth=8).reshape(-1)
        )
    return np.concatenate(feature_parts, axis=0), np.concatenate(target_parts, axis=0)


def _assert_models_equal(left: GBDTChannelModel, right: GBDTChannelModel) -> None:
    assert left.channel == right.channel
    assert int(left.baseline_q8) == int(right.baseline_q8)
    assert len(left.trees) == len(right.trees)
    for left_tree, right_tree in zip(left.trees, right.trees, strict=True):
        np.testing.assert_array_equal(left_tree.feature_index, right_tree.feature_index)
        np.testing.assert_array_equal(left_tree.threshold_q16, right_tree.threshold_q16)
        np.testing.assert_array_equal(left_tree.left_child, right_tree.left_child)
        np.testing.assert_array_equal(left_tree.right_child, right_tree.right_child)
        np.testing.assert_array_equal(left_tree.leaf_value_q8, right_tree.leaf_value_q8)
        np.testing.assert_array_equal(left_tree.is_leaf, right_tree.is_leaf)


def test_gbdt_resolve_configs_defaults_to_full_32_grid_and_selection_helpers_passes() -> None:
    resolved = _resolve_configs(None)
    expected = enumerate_gbdt_configs()
    lower = _config(loss="absolute_error", learning_rate=0.05, max_iter=150)
    higher = _config(loss="squared_error", learning_rate=0.1, max_iter=300)
    channel_models = build_gbdt_channel_models()
    metrics = ValidationMetrics.from_channels(
        {
            channel: ChannelValidationMetrics(
                channel=channel,
                entropy=1.0,
                mae=1.0,
                sample_count=10,
            )
            for channel in CHANNEL_ORDER
        }
    )

    assert len(resolved) == 32
    assert resolved == expected
    assert pipeline_module.gbdt_config_sort_key(lower) == (
        "absolute_error",
        0.05,
        150,
        31,
        50,
        0.0,
        255,
        False,
        42,
    )
    assert pipeline_module.gbdt_config_sort_key(lower) < pipeline_module.gbdt_config_sort_key(
        higher
    )

    model = channel_models["G"]
    expected_size = int(np.dtype(np.int32).itemsize) + sum(
        int(tree.feature_index.nbytes)
        + int(tree.threshold_q16.nbytes)
        + int(tree.left_child.nbytes)
        + int(tree.right_child.nbytes)
        + int(tree.leaf_value_q8.nbytes)
        + int(tree.is_leaf.nbytes)
        for tree in model.trees
    )
    assert pipeline_module.gbdt_model_artifact_size_bytes(model) == expected_size
    assert pipeline_module.gbdt_inference_cost(model) == float(
        sum(int(tree.is_leaf.shape[0]) for tree in model.trees)
    )

    results = [
        GridConfigResult(
            config=higher,
            validation_metrics=metrics,
            artifact_size_bytes=100,
            inference_cost=1.0,
        ),
        GridConfigResult(
            config=lower,
            validation_metrics=metrics,
            artifact_size_bytes=100,
            inference_cost=1.0,
        ),
    ]
    selected = select_best_grid_result(results, config_key=pipeline_module.gbdt_config_sort_key)
    selected_reversed = select_best_grid_result(
        list(reversed(results)),
        config_key=pipeline_module.gbdt_config_sort_key,
    )

    assert selected.config == lower
    assert selected_reversed.config == lower

    channel_results = {
        "G": [
            (ChannelValidationMetrics("G", 0.5, 1.0, 10), 10, 1.0),
            (ChannelValidationMetrics("G", 1.0, 2.0, 10), 20, 2.0),
        ],
        "R": [
            (ChannelValidationMetrics("R", 0.2, 2.0, 10), 11, 1.5),
            (ChannelValidationMetrics("R", 1.0, 3.0, 10), 21, 2.5),
        ],
        "B": [
            (ChannelValidationMetrics("B", 0.3, 3.0, 10), 12, 2.0),
            (ChannelValidationMetrics("B", 1.0, 4.0, 10), 22, 3.0),
        ],
    }
    assembled = _assemble_grid_results(
        (lower, higher),
        channel_results,
    )

    assert len(assembled) == 2
    assert assembled[0].config == lower
    assert assembled[0].validation_metrics.entropy == pytest.approx((0.5 + 0.2 + 0.3) / 3.0)
    assert assembled[0].validation_metrics.mae == pytest.approx(2.0)
    assert assembled[0].validation_metrics.sample_count == 30
    assert assembled[0].artifact_size_bytes == 33
    assert assembled[0].inference_cost == 4.5
    assert assembled[1].validation_metrics.entropy == pytest.approx(1.0)
    assert assembled[1].validation_metrics.mae == pytest.approx(3.0)
    assert assembled[1].artifact_size_bytes == 63
    assert assembled[1].inference_cost == 7.5


def test_sample_gbdt_indices_uses_train_split_and_refit_all_pixels_with_isolated_streams_passes(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = build_dataset_splits([30] * 4, seed=TRAINING_SEED)
    config = enumerate_gbdt_configs()[0]
    other_config = enumerate_gbdt_configs()[1]
    channel_index = 1
    monkeypatch.setattr(pipeline_module, "GBDT_TUNING_MAX_PIXELS_PER_CHANNEL", 40)
    monkeypatch.setattr(pipeline_module, "GBDT_REFIT_MAX_PIXELS_PER_CHANNEL", 50)
    spy = mocker.spy(pipeline_module, "sample_uniform_indices")

    tuning = _sample_gbdt_indices(
        splits,
        channel_index,
        config,
        refit=False,
        seed=TRAINING_SEED,
    )

    spy.assert_called_once_with(
        [split.train_count for split in splits],
        limit=40,
        seed=TRAINING_SEED,
        stream=gbdt_sample_stream(channel_index, config=config, refit=False),
    )
    assert sum(int(array.size) for array in tuning) == 40
    for array, split in zip(tuning, splits, strict=True):
        assert array.dtype == np.int64
        assert np.all(np.diff(array) > 0)
        assert bool(np.all(np.isin(array, split.train_indices)))
        assert np.intersect1d(array, split.validation_indices).size == 0

    repeated = _sample_gbdt_indices(
        splits,
        channel_index,
        config,
        refit=False,
        seed=TRAINING_SEED,
    )
    other_channel = _sample_gbdt_indices(
        splits,
        channel_index + 1,
        config,
        refit=False,
        seed=TRAINING_SEED,
    )
    other_configuration = _sample_gbdt_indices(
        splits,
        channel_index,
        other_config,
        refit=False,
        seed=TRAINING_SEED,
    )
    for left, right in zip(tuning, repeated, strict=True):
        np.testing.assert_array_equal(left, right)
    assert not np.array_equal(np.concatenate(tuning), np.concatenate(other_channel))
    assert not np.array_equal(np.concatenate(tuning), np.concatenate(other_configuration))

    spy.reset_mock()
    refit = _sample_gbdt_indices(
        splits,
        channel_index,
        config,
        refit=True,
        seed=TRAINING_SEED,
    )

    spy.assert_called_once_with(
        [split.pixel_count for split in splits],
        limit=50,
        seed=TRAINING_SEED,
        stream=gbdt_sample_stream(channel_index, config=config, refit=True),
    )
    assert sum(int(array.size) for array in refit) == 50
    for array, split in zip(refit, splits, strict=True):
        assert bool(np.all(array >= 0))
        assert bool(np.all(array < split.pixel_count))

    monkeypatch.setattr(pipeline_module, "GBDT_REFIT_MAX_PIXELS_PER_CHANNEL", 200)
    full_refit = _sample_gbdt_indices(
        splits,
        channel_index,
        config,
        refit=True,
        seed=TRAINING_SEED,
    )
    for array, split in zip(full_refit, splits, strict=True):
        np.testing.assert_array_equal(array, np.arange(split.pixel_count, dtype=np.int64))
        assert np.intersect1d(array, split.validation_indices).size > 0


def test_prepare_gbdt_tuning_data_uses_train_split_and_deployment_integer_metrics_passes(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = _dataset(count=3, height=5, width=5, seed=DEFAULT_SEED)
    splits = build_dataset_splits([25] * 3, seed=TRAINING_SEED)
    channel_index = 1
    config = enumerate_gbdt_configs()[0]
    monkeypatch.setattr(pipeline_module, "GBDT_TUNING_MAX_PIXELS_PER_CHANNEL", 16)
    spy = mocker.spy(pipeline_module, "sample_uniform_indices")

    data = _prepare_channel_tuning_data(
        images,
        splits,
        channel_index,
        config,
        seed=TRAINING_SEED,
    )

    spy.assert_called_once_with(
        [split.train_count for split in splits],
        limit=16,
        seed=TRAINING_SEED,
        stream=gbdt_sample_stream(channel_index, config=config, refit=False),
    )
    feature_count = len(feature_names(channel_index))
    positions = sample_uniform_indices(
        [split.train_count for split in splits],
        limit=16,
        seed=TRAINING_SEED,
        stream=gbdt_sample_stream(channel_index, config=config, refit=False),
    )
    expected_train_features: list[np.ndarray] = []
    expected_train_targets: list[np.ndarray] = []
    expected_validation_features: list[np.ndarray] = []
    expected_validation_actual: list[np.ndarray] = []
    expected_validation_contexts: list[np.ndarray] = []
    for image, split, image_positions in zip(images, splits, positions, strict=True):
        feature_rows = extract_feature_plane(image.image, channel_index, bit_depth=8).reshape(
            -1, feature_count
        )
        target_rows = extract_target_plane(image.image, channel_index, bit_depth=8).reshape(-1)
        selected = split.train_indices[image_positions]
        assert np.intersect1d(selected, split.validation_indices).size == 0
        expected_train_features.append(feature_rows[selected])
        expected_train_targets.append(target_rows[selected])
        validation_indices = split.validation_indices
        expected_validation_features.append(feature_rows[validation_indices])
        expected_validation_actual.append(
            np.asarray(image.image[..., channel_index], dtype=np.int64).reshape(-1)[
                validation_indices
            ]
        )
        expected_validation_contexts.append(
            np.asarray(compute_context_plane(image.image, channel_index, bit_depth=8)).reshape(-1)[
                validation_indices
            ]
        )

    assert data.train_features.dtype == np.int64
    assert data.train_targets.dtype == np.int64
    assert data.train_features.shape == (16, feature_count)
    assert data.train_targets.shape == (16,)
    assert data.validation_features.shape == (6, feature_count)
    np.testing.assert_array_equal(
        data.train_features,
        np.concatenate(expected_train_features, axis=0),
    )
    np.testing.assert_array_equal(
        data.train_targets,
        np.concatenate(expected_train_targets, axis=0),
    )
    np.testing.assert_array_equal(
        data.validation_features,
        np.concatenate(expected_validation_features, axis=0),
    )
    np.testing.assert_array_equal(
        data.validation_actual,
        np.concatenate(expected_validation_actual, axis=0),
    )
    np.testing.assert_array_equal(
        data.validation_contexts,
        np.concatenate(expected_validation_contexts, axis=0),
    )

    models = build_gbdt_channel_models()
    model = models["R"]
    predictor = GBDTPredictor((models["G"], models["R"], models["B"]))
    expected_predictions = np.concatenate(
        [
            np.asarray(
                predictor.predict_channel(image.image, channel_index, bit_depth=8),
                dtype=np.int64,
            ).reshape(-1)[split.validation_indices]
            for image, split in zip(images, splits, strict=True)
        ]
    )
    predictions = _predict_from_features(model, data.validation_features)
    residuals = data.validation_actual - expected_predictions
    contexts = np.concatenate(expected_validation_contexts, axis=0)

    assert predictions.dtype == np.int64
    np.testing.assert_array_equal(predictions, expected_predictions)
    assert bool(np.all(predictions >= 0))
    assert bool(np.all(predictions <= 255))
    metrics = _evaluate_channel_predictions("R", model, data)
    assert metrics == ChannelValidationMetrics(
        channel="R",
        entropy=conditional_residual_entropy(residuals, contexts),
        mae=mean_absolute_error(residuals),
        sample_count=6,
    )


def test_gbdt_evaluate_grid_sampling_is_order_independent_and_isolated_per_config_passes(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = _dataset(count=3, height=5, width=5, seed=DEFAULT_SEED)
    splits = build_dataset_splits([25] * 3, seed=TRAINING_SEED)
    configs = (enumerate_gbdt_configs()[0], enumerate_gbdt_configs()[1])
    models = build_gbdt_channel_models()
    monkeypatch.setattr(pipeline_module, "GBDT_TUNING_MAX_PIXELS_PER_CHANNEL", 14)
    captured: list[dict[str, Any]] = []

    def fake_fit(
        features: np.ndarray,
        targets: np.ndarray,
        *,
        channel: str,
        config: GBDTConfig,
    ) -> GBDTChannelFit:
        captured.append(
            {
                "features": features.copy(),
                "targets": targets.copy(),
                "channel": channel,
                "config": config,
            }
        )
        return GBDTChannelFit(model=models[channel], metadata={"channel": channel})

    mocker.patch.object(pipeline_module, "fit_gbdt_channel", side_effect=fake_fit)

    forward = _evaluate_grid_channels(
        images,
        splits,
        configs,
        seed=TRAINING_SEED,
        progress=None,
    )
    forward_capture = {
        (entry["channel"], entry["config"]): (entry["features"], entry["targets"])
        for entry in captured
    }
    captured.clear()
    reversed_configs = tuple(reversed(configs))
    reversed_results = _evaluate_grid_channels(
        images,
        splits,
        reversed_configs,
        seed=TRAINING_SEED,
        progress=None,
    )
    reversed_capture = {
        (entry["channel"], entry["config"]): (entry["features"], entry["targets"])
        for entry in captured
    }

    expected_keys = {(channel, config) for channel in CHANNEL_ORDER for config in configs}
    assert set(forward_capture) == expected_keys
    assert set(reversed_capture) == expected_keys
    for key in expected_keys:
        np.testing.assert_array_equal(forward_capture[key][0], reversed_capture[key][0])
        np.testing.assert_array_equal(forward_capture[key][1], reversed_capture[key][1])
    for channel in CHANNEL_ORDER:
        forward_by_config = {
            config: forward[channel][index] for index, config in enumerate(configs)
        }
        reversed_by_config = {
            config: reversed_results[channel][index]
            for index, config in enumerate(reversed_configs)
        }
        assert forward_by_config == reversed_by_config
        assert not np.array_equal(
            forward_capture[(channel, configs[0])][0],
            forward_capture[(channel, configs[1])][0],
        )
    assert forward["G"][0][0].sample_count == 6
    assert forward["G"][0][1] == pipeline_module.gbdt_model_artifact_size_bytes(models["G"])
    assert forward["G"][0][2] == pipeline_module.gbdt_inference_cost(models["G"])


def test_run_gbdt_training_selects_g_r_b_average_refits_all_pixels_and_writes_metadata_passes(  # noqa: PLR0915 - one scenario pins selection, refit and full metadata
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    images = _dataset(count=24, height=2, width=3, seed=DEFAULT_SEED)
    config_g_best = _config(loss="squared_error", learning_rate=0.1)
    config_best = _config(loss="absolute_error", learning_rate=0.05, max_leaf_nodes=63)
    config_c = _config(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=300,
        l2_regularization=0.1,
    )
    configs = (config_g_best, config_best, config_c)
    specs = {
        "G": [(0.1, 1.0, 100, 1.0), (0.5, 2.0, 120, 2.0), (0.4, 3.0, 80, 1.0)],
        "R": [(0.9, 2.0, 100, 1.0), (0.2, 3.0, 120, 2.0), (0.5, 1.0, 80, 1.0)],
        "B": [(0.9, 3.0, 100, 1.0), (0.3, 4.0, 120, 2.0), (0.6, 2.0, 80, 1.0)],
    }
    channel_results = {
        channel: [
            (
                ChannelValidationMetrics(
                    channel=channel,
                    entropy=entropy,
                    mae=mae,
                    sample_count=24,
                ),
                size,
                cost,
            )
            for entropy, mae, size, cost in specs[channel]
        ]
        for channel in CHANNEL_ORDER
    }
    expected_grid_results: list[dict[str, object]] = []
    for config_index, config in enumerate(configs):
        expected_metrics = ValidationMetrics.from_channels(
            {channel: channel_results[channel][config_index][0] for channel in CHANNEL_ORDER}
        )
        expected_grid_results.append(
            {
                "configuration": config.as_metadata(),
                "validation_entropy": expected_metrics.entropy,
                "validation_mae": expected_metrics.mae,
                "validation_metrics": expected_metrics.as_metadata(),
                "artifact_size_bytes": sum(
                    channel_results[channel][config_index][1] for channel in CHANNEL_ORDER
                ),
                "inference_cost": sum(
                    channel_results[channel][config_index][2] for channel in CHANNEL_ORDER
                ),
            }
        )
    refit_models = build_gbdt_channel_models()
    refit_calls: list[dict[str, Any]] = []

    def fake_fit(
        features: np.ndarray,
        targets: np.ndarray,
        *,
        channel: str,
        config: GBDTConfig,
    ) -> GBDTChannelFit:
        refit_calls.append(
            {
                "features": features.copy(),
                "targets": targets.copy(),
                "channel": channel,
                "config": config,
            }
        )
        return GBDTChannelFit(model=refit_models[channel], metadata={"channel": channel})

    dataset_dir = tmp_path / "dataset"
    models_root = tmp_path / "models"
    progress_messages: list[str] = []
    load_mock = mocker.patch.object(
        pipeline_module,
        "load_kodak_dataset",
        return_value=images,
    )
    evaluate_mock = mocker.patch.object(
        pipeline_module,
        "_evaluate_grid_channels",
        return_value=channel_results,
    )
    mocker.patch.object(pipeline_module, "fit_gbdt_channel", side_effect=fake_fit)
    sampling_spy = mocker.spy(pipeline_module, "sample_uniform_indices")

    result = pipeline_module.run_gbdt_training(
        dataset_dir=dataset_dir,
        models_root=models_root,
        version="vtest",
        seed=TRAINING_SEED,
        configs=configs,
        progress=progress_messages.append,
    )

    load_mock.assert_called_once_with(dataset_dir)
    evaluate_mock.assert_called_once()
    evaluate_call = evaluate_mock.call_args
    assert evaluate_call.args[0] is images
    assert evaluate_call.args[2] == configs
    assert evaluate_call.kwargs["seed"] == TRAINING_SEED
    split_call = evaluate_call.args[1]
    assert len(split_call) == 24
    expected_splits = build_dataset_splits([6] * 24, seed=TRAINING_SEED)
    for actual_split, expected_split in zip(split_call, expected_splits, strict=True):
        np.testing.assert_array_equal(
            actual_split.validation_indices,
            expected_split.validation_indices,
        )
        np.testing.assert_array_equal(actual_split.train_indices, expected_split.train_indices)
    expected_refit_streams = [
        call(
            [6] * 24,
            limit=GBDT_REFIT_MAX_PIXELS_PER_CHANNEL,
            seed=TRAINING_SEED,
            stream=gbdt_sample_stream(channel_index, config=config_best, refit=True),
        )
        for channel_index in range(3)
    ]
    assert sampling_spy.call_args_list == expected_refit_streams
    assert [entry["channel"] for entry in refit_calls] == list(CHANNEL_ORDER)
    for channel_index in range(len(CHANNEL_ORDER)):
        refit_call = refit_calls[channel_index]
        expected_features, expected_targets = _expected_full_samples(images, channel_index)
        assert refit_call["config"] == config_best
        assert refit_call["features"].dtype == np.int64
        assert refit_call["targets"].dtype == np.int64
        assert refit_call["features"].shape == (144, len(feature_names(channel_index)))
        assert refit_call["targets"].shape == (144,)
        np.testing.assert_array_equal(refit_call["features"], expected_features)
        np.testing.assert_array_equal(refit_call["targets"], expected_targets)

    selected_metrics = ValidationMetrics.from_channels(
        {channel: channel_results[channel][1][0] for channel in CHANNEL_ORDER}
    )
    assert result.selected_config == config_best
    assert result.validation_metrics.entropy == pytest.approx(
        (0.5 + 0.2 + 0.3) / 3.0,
        abs=1e-12,
    )
    assert result.validation_metrics.mae == pytest.approx(3.0, abs=1e-12)
    assert result.validation_metrics.sample_count == 72
    assert result.validation_metrics.as_metadata() == selected_metrics.as_metadata()
    assert len(result.grid_results) == 3
    assert tuple(item.config for item in result.grid_results) == configs
    assert result.bundle_dir == models_root / GBDT_ID / "vtest"
    assert any("Selected gbdt configuration" in message for message in progress_messages)
    assert any("Validated bundle" in message for message in progress_messages)
    for channel in CHANNEL_ORDER:
        _assert_models_equal(result.models[channel], refit_models[channel])

    metadata = result.metadata
    assert (
        validate_bundle(
            result.bundle_dir,
            expected_method=GBDT_ID,
            expected_version="vtest",
        )
        == metadata
    )
    expected_sampling = {
        "tuning": {
            "rule": GBDT_TUNING_SAMPLING_RULE,
            "rng": GBDT_TUNING_RNG_DESCRIPTION,
            "seed": TRAINING_SEED,
            "max_pixels_per_channel": GBDT_TUNING_MAX_PIXELS_PER_CHANNEL,
            "available_pixels_per_channel": {"G": 120, "R": 120, "B": 120},
            "sampled_pixels_per_channel": {"G": 120, "R": 120, "B": 120},
        },
        "refit": {
            "rule": GBDT_REFIT_SAMPLING_RULE,
            "rng": GBDT_REFIT_RNG_DESCRIPTION,
            "seed": TRAINING_SEED,
            "max_pixels_per_channel": GBDT_REFIT_MAX_PIXELS_PER_CHANNEL,
            "available_pixels_per_channel": {"G": 144, "R": 144, "B": 144},
            "sampled_pixels_per_channel": {"G": 144, "R": 144, "B": 144},
        },
    }
    expected_images = [
        {
            "filename": f"{index:02d}.png",
            "width": 3,
            "height": 2,
            "pixels": 6,
            "train_pixels": 5,
            "validation_pixels": 1,
        }
        for index in range(1, 25)
    ]
    assert metadata.predictor.value == GBDT_ID
    assert metadata.version == "vtest"
    assert metadata.seed == TRAINING_SEED
    assert metadata.dataset_files == [f"{index:02d}.png" for index in range(1, 25)]
    assert metadata.split == {
        "rule": SPLIT_RULE_DESCRIPTION,
        "train_fraction": SPLIT_TRAIN_FRACTION,
        "validation_fraction": SPLIT_VALIDATION_FRACTION,
        "validation_count_formula": "max(1, int(0.10 * height * width))",
        "rng": SPLIT_RNG_DESCRIPTION,
        "image_order": "sorted dataset filename order",
        "seed": TRAINING_SEED,
        "images": expected_images,
        "sampling": expected_sampling,
    }
    assert metadata.tuning["method"] == GBDT_ID
    assert metadata.tuning["primary_metric"] == PRIMARY_METRIC_ID
    assert metadata.tuning["tie_breakers"] == list(TIE_BREAKER_ORDER)
    assert metadata.tuning["grid_size"] == 3
    assert metadata.tuning["selected_configuration"] == config_best.as_metadata()
    assert metadata.tuning["validation_metrics"] == selected_metrics.as_metadata()
    assert metadata.tuning["grid_results"] == expected_grid_results
    assert metadata.tuning["sampling"] == expected_sampling
    assert metadata.quantization == gbdt_quantization_metadata()
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["type"] == GBDT_ID
    assert metadata.architecture["selected_configuration"] == config_best.as_metadata()
    assert metadata.architecture["validation_context_model"] == CONTEXT_MODEL_ID
    assert metadata.architecture["validation_context_count"] == CONTEXT_COUNT
    assert metadata.architecture["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["tree_structure_version"] == TREE_STRUCTURE_VERSION
    assert metadata.architecture["threshold_structure_version"] == THRESHOLD_STRUCTURE_VERSION
    assert metadata.architecture["leaf_structure_version"] == LEAF_STRUCTURE_VERSION
    assert metadata.architecture["fixed_settings"] == gbdt_fixed_settings()
    assert metadata.architecture["hyperparameters"] == config_best.as_metadata()
    architecture_channels = cast(dict[str, dict[str, object]], metadata.architecture["channels"])
    for channel in CHANNEL_ORDER:
        model = refit_models[channel]
        channel_arch = architecture_channels[channel]
        assert channel_arch["feature_count"] == len(feature_names(CHANNEL_ORDER.index(channel)))
        assert channel_arch["baseline_q8"] == int(model.baseline_q8)
        assert channel_arch["tree_count"] == len(model.trees)
        assert channel_arch["node_count"] == sum(int(tree.is_leaf.shape[0]) for tree in model.trees)
        assert channel_arch["leaf_count"] == sum(
            int(np.count_nonzero(tree.is_leaf)) for tree in model.trees
        )
    assert metadata.libraries == {
        "joblib": installed_version("joblib"),
        "numpy": installed_version("numpy"),
        "scikit-learn": installed_version("scikit-learn"),
    }
    assert {path.name for path in result.bundle_dir.iterdir()} == {
        "G.joblib",
        "R.joblib",
        "B.joblib",
        "metadata.json",
    }
    for channel in CHANNEL_ORDER:
        entry = metadata.channels[channel]
        artifact_path = result.bundle_dir / entry.filename
        assert entry.filename == f"{channel}.joblib"
        assert entry.sha256 == sha256_file(artifact_path)
    assert metadata.bundle_hash == compute_bundle_hash(
        method=GBDT_ID,
        version="vtest",
        schema_version=1,
        channels=metadata.channels,
    )
    loaded_bundle = load_bundle(result.bundle_dir)
    assert loaded_bundle.bundle_hash == metadata.bundle_hash
    for channel in CHANNEL_ORDER:
        artifact = cast(GBDTChannelModel, loaded_bundle.channel(channel))
        _assert_models_equal(artifact, refit_models[channel])

    second_models_root = tmp_path / "models-second"
    second = pipeline_module.run_gbdt_training(
        dataset_dir=dataset_dir,
        models_root=second_models_root,
        version="vtest",
        seed=TRAINING_SEED,
        configs=configs,
        progress=None,
    )
    assert second.metadata == metadata
    assert (second_models_root / GBDT_ID / "vtest" / "metadata.json").read_bytes() == (
        result.bundle_dir / "metadata.json"
    ).read_bytes()


def test_run_gbdt_training_rejects_invalid_arguments_before_dataset_load_fails(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    load_mock = mocker.patch.object(
        pipeline_module,
        "load_kodak_dataset",
        side_effect=AssertionError("dataset must not be loaded"),
    )
    models_root = tmp_path / "models"

    with pytest.raises(ValueError, match="at least one grid configuration"):
        pipeline_module.run_gbdt_training(
            dataset_dir=tmp_path / "dataset",
            models_root=models_root,
            configs=(),
        )
    with pytest.raises(TypeError, match="GBDTConfig"):
        pipeline_module.run_gbdt_training(
            dataset_dir=tmp_path / "dataset",
            models_root=models_root,
            configs=cast(Any, ("not-a-config",)),
        )
    with pytest.raises(TypeError, match=r"models_root must be a pathlib\.Path"):
        pipeline_module.run_gbdt_training(
            dataset_dir=tmp_path / "dataset",
            models_root=cast(Path, str(models_root)),
            configs=(_config(),),
        )
    load_mock.assert_not_called()
