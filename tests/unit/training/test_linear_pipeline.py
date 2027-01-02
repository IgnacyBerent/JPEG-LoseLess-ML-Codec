from pathlib import Path
from typing import Any, cast
from unittest.mock import call

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.entropy.context import compute_context_plane
from jpg_compress.format import load_bundle, validate_bundle
from jpg_compress.format.artifacts import compute_bundle_hash, sha256_file
from jpg_compress.predictors.features import (
    FEATURE_CONTRACT_VERSION,
    extract_feature_plane,
    extract_target_plane,
    feature_names,
)
from jpg_compress.predictors.linear import (
    CONTEXT_KMEANS,
    CONTEXT_QUANTIZED_GRADIENTS,
    LinearChannelModel,
    LinearPredictor,
)
from jpg_compress.predictors.registry import LINEAR_ID
from jpg_compress.training import linear_pipeline as pipeline_module
from jpg_compress.training.dataset import DatasetImage
from jpg_compress.training.linear import (
    LOSS_IRLS_L1,
    LOSS_L2_RIDGE,
    TRAINING_SEED,
    LinearChannelFit,
    LinearConfig,
    linear_quantization_metadata,
)
from jpg_compress.training.linear_pipeline import (
    _evaluate_grid_channels,
    _predict_from_features,
    _prepare_channel_refit_data,
    _prepare_channel_tuning_data,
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
    LINEAR_REFIT_RNG_DESCRIPTION,
    LINEAR_REFIT_SAMPLING_RULE,
    LINEAR_TUNING_RNG_DESCRIPTION,
    LINEAR_TUNING_SAMPLING_RULE,
    MAX_LINEAR_TRAIN_PIXELS,
    SPLIT_RNG_DESCRIPTION,
    SPLIT_RULE_DESCRIPTION,
    SPLIT_TRAIN_FRACTION,
    SPLIT_VALIDATION_FRACTION,
    build_dataset_splits,
    linear_sample_stream,
    sample_uniform_indices,
)
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_image,
    build_linear_channel_model,
    build_linear_channel_models,
)


def _config(
    *,
    context_mode: str = CONTEXT_QUANTIZED_GRADIENTS,
    context_count: int = 4,
    alpha: float = 0.1,
    loss: str = LOSS_L2_RIDGE,
    seed: int = TRAINING_SEED,
) -> LinearConfig:
    return LinearConfig(
        context_mode=context_mode,
        context_count=context_count,
        alpha=alpha,
        loss=loss,
        seed=seed,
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


def test_linear_selection_helpers_sort_lexicographically_and_size_models_passes() -> None:
    lower = _config(alpha=0.1)
    higher = _config(alpha=1.0)
    gradient_model = build_linear_channel_models(
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=4,
        seed=DEFAULT_SEED,
    )["G"]
    kmeans_model = build_linear_channel_model(
        "G",
        context_mode=CONTEXT_KMEANS,
        context_count=4,
        seed=DEFAULT_SEED,
    )
    feature_count = len(feature_names(0))

    assert pipeline_module.linear_config_sort_key(lower) == (
        CONTEXT_QUANTIZED_GRADIENTS,
        4,
        0.1,
        LOSS_L2_RIDGE,
    )
    assert pipeline_module.linear_config_sort_key(lower) < pipeline_module.linear_config_sort_key(
        higher
    )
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
    selected = select_best_grid_result(results, config_key=pipeline_module.linear_config_sort_key)
    assert selected.config == lower
    assert pipeline_module.linear_model_artifact_size_bytes(gradient_model) == (
        int(gradient_model.weights_q16.nbytes) + int(gradient_model.bias_q16.nbytes)
    )
    assert kmeans_model.centers is not None
    assert pipeline_module.linear_model_artifact_size_bytes(kmeans_model) == (
        int(kmeans_model.weights_q16.nbytes)
        + int(kmeans_model.bias_q16.nbytes)
        + int(kmeans_model.centers.nbytes)
    )
    assert pipeline_module.linear_inference_cost(gradient_model) == float(feature_count) + 3.0
    assert pipeline_module.linear_inference_cost(kmeans_model) == float(
        feature_count + 4 * feature_count
    )
    assert pipeline_module.linear_inference_cost(
        kmeans_model
    ) > pipeline_module.linear_inference_cost(gradient_model)


def test_prepare_channel_tuning_data_uses_only_train_split_and_isolated_sampling_passes(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = _dataset(count=4, height=5, width=6, seed=DEFAULT_SEED)
    splits = build_dataset_splits([30, 30, 30, 30], seed=TRAINING_SEED)
    monkeypatch.setattr(pipeline_module, "MAX_LINEAR_TRAIN_PIXELS", 50)
    spy = mocker.spy(pipeline_module, "sample_uniform_indices")
    channel_selections: dict[int, tuple[np.ndarray, ...]] = {}

    for channel_index in range(3):
        spy.reset_mock()
        data = _prepare_channel_tuning_data(
            images,
            splits,
            channel_index,
            seed=TRAINING_SEED,
        )
        spy.assert_called_once_with(
            [split.train_count for split in splits],
            limit=50,
            seed=TRAINING_SEED,
            stream=linear_sample_stream(channel_index, refit=False),
        )
        feature_count = len(feature_names(channel_index))
        positions = sample_uniform_indices(
            [split.train_count for split in splits],
            limit=50,
            seed=TRAINING_SEED,
            stream=linear_sample_stream(channel_index, refit=False),
        )
        channel_selections[channel_index] = positions
        assert data.train_features.dtype == np.int64
        assert data.train_targets.dtype == np.int64
        assert data.validation_features.dtype == np.int64
        assert data.validation_actual.dtype == np.int64
        assert data.validation_contexts.dtype == np.int64
        assert data.train_features.shape == (50, feature_count)
        assert data.train_targets.shape == (50,)
        assert data.validation_features.shape == (12, feature_count)
        assert data.validation_actual.shape == (12,)
        assert data.validation_contexts.shape == (12,)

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
            selected_indices = split.train_indices[image_positions]
            assert np.intersect1d(selected_indices, split.validation_indices).size == 0
            assert bool(np.all(np.isin(selected_indices, split.train_indices)))
            expected_train_features.append(feature_rows[selected_indices])
            expected_train_targets.append(target_rows[selected_indices])
            validation_indices = split.validation_indices
            expected_validation_features.append(feature_rows[validation_indices])
            expected_validation_actual.append(
                np.asarray(image.image[..., channel_index], dtype=np.int64).reshape(-1)[
                    validation_indices
                ]
            )
            expected_validation_contexts.append(
                np.asarray(compute_context_plane(image.image, channel_index, bit_depth=8)).reshape(
                    -1
                )[validation_indices]
            )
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

        repeated = _prepare_channel_tuning_data(
            images,
            splits,
            channel_index,
            seed=TRAINING_SEED,
        )
        np.testing.assert_array_equal(repeated.train_features, data.train_features)
        np.testing.assert_array_equal(repeated.train_targets, data.train_targets)
        np.testing.assert_array_equal(repeated.validation_features, data.validation_features)
    assert not np.array_equal(
        np.concatenate(channel_selections[0]),
        np.concatenate(channel_selections[1]),
    )


def test_prepare_channel_refit_data_samples_all_pixels_with_isolated_refit_stream_passes(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = _dataset(count=2, height=4, width=5, seed=DEFAULT_SEED)
    channel_index = 2
    spy = mocker.spy(pipeline_module, "sample_uniform_indices")

    monkeypatch.setattr(pipeline_module, "MAX_LINEAR_TRAIN_PIXELS", 15)
    sampled_features, sampled_targets = _prepare_channel_refit_data(
        images,
        channel_index,
        seed=TRAINING_SEED,
    )

    spy.assert_called_once_with(
        [20, 20],
        limit=15,
        seed=TRAINING_SEED,
        stream=linear_sample_stream(channel_index, refit=True),
    )
    feature_count = len(feature_names(channel_index))
    positions = sample_uniform_indices(
        [20, 20],
        limit=15,
        seed=TRAINING_SEED,
        stream=linear_sample_stream(channel_index, refit=True),
    )
    expected_features: list[np.ndarray] = []
    expected_targets: list[np.ndarray] = []
    for image, image_positions in zip(images, positions, strict=True):
        feature_rows = extract_feature_plane(image.image, channel_index, bit_depth=8).reshape(
            -1, feature_count
        )
        target_rows = extract_target_plane(image.image, channel_index, bit_depth=8).reshape(-1)
        expected_features.append(feature_rows[image_positions])
        expected_targets.append(target_rows[image_positions])
    assert sampled_features.dtype == np.int64
    assert sampled_targets.dtype == np.int64
    assert sampled_features.shape == (15, feature_count)
    assert sampled_targets.shape == (15,)
    np.testing.assert_array_equal(
        sampled_features,
        np.concatenate(expected_features, axis=0),
    )
    np.testing.assert_array_equal(
        sampled_targets,
        np.concatenate(expected_targets, axis=0),
    )

    spy.reset_mock()
    monkeypatch.setattr(pipeline_module, "MAX_LINEAR_TRAIN_PIXELS", MAX_LINEAR_TRAIN_PIXELS)
    all_features, all_targets = _prepare_channel_refit_data(
        images,
        channel_index,
        seed=TRAINING_SEED,
    )
    expected_all_features, expected_all_targets = _expected_full_samples(images, channel_index)

    spy.assert_called_once_with(
        [20, 20],
        limit=MAX_LINEAR_TRAIN_PIXELS,
        seed=TRAINING_SEED,
        stream=linear_sample_stream(channel_index, refit=True),
    )
    assert MAX_LINEAR_TRAIN_PIXELS == 2_000_000
    assert all_features.shape == (40, feature_count)
    assert all_targets.shape == (40,)
    np.testing.assert_array_equal(all_features, expected_all_features)
    np.testing.assert_array_equal(all_targets, expected_all_targets)


@pytest.mark.parametrize(
    "context_mode",
    [CONTEXT_QUANTIZED_GRADIENTS, CONTEXT_KMEANS],
    ids=["quantized-gradients", "kmeans"],
)
def test_predict_from_features_matches_deployment_integer_predictor_passes(
    context_mode: str,
) -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED + 1)
    models = build_linear_channel_models(
        context_mode=context_mode,
        context_count=4,
        seed=DEFAULT_SEED,
    )
    predictor = LinearPredictor((models["G"], models["R"], models["B"]))

    for channel_index, channel in enumerate(CHANNEL_ORDER):
        feature_plane = extract_feature_plane(image, channel_index, bit_depth=8)
        features = np.asarray(
            feature_plane.reshape(-1, feature_plane.shape[-1]),
            dtype=np.int64,
        )
        predictions = _predict_from_features(models[channel], features)
        expected = predictor.predict_channel(image, channel_index, bit_depth=8).reshape(-1)

        assert predictions.dtype == np.int64
        np.testing.assert_array_equal(predictions, expected)
        assert bool(np.all(predictions >= 0))
        assert bool(np.all(predictions <= 255))


def test_evaluate_grid_channels_samples_once_per_channel_and_uses_deployment_metrics_passes(
    mocker: MockerFixture,
) -> None:
    images = _dataset(count=3, height=5, width=5, seed=DEFAULT_SEED)
    splits = build_dataset_splits([25, 25, 25], seed=TRAINING_SEED)
    configs = (_config(alpha=0.1, context_count=4), _config(alpha=1.0, context_count=4))
    models = build_linear_channel_models(
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=4,
        seed=DEFAULT_SEED,
    )
    predictor = LinearPredictor((models["G"], models["R"], models["B"]))
    fit_calls: list[dict[str, Any]] = []

    def fake_fit(
        features: np.ndarray,
        targets: np.ndarray,
        *,
        channel: str,
        config: LinearConfig,
    ) -> LinearChannelFit:
        fit_calls.append(
            {
                "features": features.copy(),
                "targets": targets.copy(),
                "channel": channel,
                "config": config,
            }
        )
        return LinearChannelFit(model=models[channel], metadata={"channel": channel})

    mocker.patch.object(pipeline_module, "fit_linear_channel", side_effect=fake_fit)

    results = _evaluate_grid_channels(
        images,
        splits,
        configs,
        seed=TRAINING_SEED,
        progress=None,
    )

    assert tuple(results) == CHANNEL_ORDER
    assert len(fit_calls) == len(CHANNEL_ORDER) * len(configs)
    expected_order = [(channel, config) for channel in CHANNEL_ORDER for config in configs]
    assert [(call["channel"], call["config"]) for call in fit_calls] == expected_order
    for channel_index, channel in enumerate(CHANNEL_ORDER):
        channel_calls = fit_calls[channel_index * len(configs) : (channel_index + 1) * len(configs)]
        np.testing.assert_array_equal(
            channel_calls[0]["features"],
            channel_calls[1]["features"],
        )
        np.testing.assert_array_equal(
            channel_calls[0]["targets"],
            channel_calls[1]["targets"],
        )
        expected_train_features: list[np.ndarray] = []
        expected_train_targets: list[np.ndarray] = []
        feature_count = len(feature_names(channel_index))
        for image, split in zip(images, splits, strict=True):
            feature_rows = extract_feature_plane(image.image, channel_index, bit_depth=8).reshape(
                -1, feature_count
            )
            target_rows = extract_target_plane(image.image, channel_index, bit_depth=8).reshape(-1)
            expected_train_features.append(feature_rows[split.train_indices])
            expected_train_targets.append(target_rows[split.train_indices])
        np.testing.assert_array_equal(
            channel_calls[0]["features"],
            np.concatenate(expected_train_features, axis=0),
        )
        np.testing.assert_array_equal(
            channel_calls[0]["targets"],
            np.concatenate(expected_train_targets, axis=0),
        )

        expected_predictions: list[np.ndarray] = []
        expected_actual: list[np.ndarray] = []
        expected_contexts: list[np.ndarray] = []
        for image, split in zip(images, splits, strict=True):
            predictions = predictor.predict_channel(image.image, channel_index, bit_depth=8)
            validation_indices = split.validation_indices
            expected_predictions.append(
                np.asarray(predictions, dtype=np.int64).reshape(-1)[validation_indices]
            )
            expected_actual.append(
                np.asarray(image.image[..., channel_index], dtype=np.int64).reshape(-1)[
                    validation_indices
                ]
            )
            expected_contexts.append(
                np.asarray(compute_context_plane(image.image, channel_index, bit_depth=8)).reshape(
                    -1
                )[validation_indices]
            )
        residuals = np.concatenate(expected_actual, axis=0) - np.concatenate(
            expected_predictions, axis=0
        )
        contexts = np.concatenate(expected_contexts, axis=0)
        expected_metrics = ChannelValidationMetrics(
            channel=channel,
            entropy=conditional_residual_entropy(residuals, contexts),
            mae=mean_absolute_error(residuals),
            sample_count=int(residuals.size),
        )
        for config_index in range(len(configs)):
            metrics, artifact_size, inference_cost = results[channel][config_index]
            assert metrics.channel == expected_metrics.channel
            assert metrics.sample_count == expected_metrics.sample_count == 6
            assert metrics.entropy == pytest.approx(expected_metrics.entropy, abs=1e-12)
            assert metrics.mae == pytest.approx(expected_metrics.mae, abs=1e-12)
            assert artifact_size == pipeline_module.linear_model_artifact_size_bytes(
                models[channel]
            )
            assert inference_cost == pipeline_module.linear_inference_cost(models[channel])


def test_run_linear_training_selects_g_r_b_average_refits_all_pixels_and_writes_metadata_passes(  # noqa: PLR0915 - one scenario pins selection, refit and full metadata
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    images = _dataset(count=24, height=2, width=3, seed=DEFAULT_SEED)
    config_g_best = _config(
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=4,
        alpha=0.1,
        loss=LOSS_L2_RIDGE,
    )
    config_best = _config(
        context_mode=CONTEXT_KMEANS,
        context_count=8,
        alpha=1.0,
        loss=LOSS_IRLS_L1,
    )
    config_c = _config(
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=16,
        alpha=10.0,
        loss=LOSS_L2_RIDGE,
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
    refit_models = build_linear_channel_models(
        context_mode=CONTEXT_KMEANS,
        context_count=8,
        seed=DEFAULT_SEED,
    )
    refit_calls: list[dict[str, Any]] = []

    def fake_fit(
        features: np.ndarray,
        targets: np.ndarray,
        *,
        channel: str,
        config: LinearConfig,
    ) -> LinearChannelFit:
        refit_calls.append(
            {
                "features": features.copy(),
                "targets": targets.copy(),
                "channel": channel,
                "config": config,
            }
        )
        return LinearChannelFit(model=refit_models[channel], metadata={"channel": channel})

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
    mocker.patch.object(pipeline_module, "fit_linear_channel", side_effect=fake_fit)
    sampling_spy = mocker.spy(pipeline_module, "sample_uniform_indices")

    result = pipeline_module.run_linear_training(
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
            limit=MAX_LINEAR_TRAIN_PIXELS,
            seed=TRAINING_SEED,
            stream=linear_sample_stream(channel_index, refit=True),
        )
        for channel_index in range(3)
    ]
    assert sampling_spy.call_args_list == expected_refit_streams
    assert [call["channel"] for call in refit_calls] == list(CHANNEL_ORDER)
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
    assert result.bundle_dir == models_root / "linear" / "vtest"
    assert any("Selected linear configuration" in message for message in progress_messages)
    assert any("Validated bundle" in message for message in progress_messages)
    for channel in CHANNEL_ORDER:
        np.testing.assert_array_equal(
            result.models[channel].weights_q16,
            refit_models[channel].weights_q16,
        )
        np.testing.assert_array_equal(
            result.models[channel].bias_q16,
            refit_models[channel].bias_q16,
        )

    metadata = result.metadata
    assert (
        validate_bundle(
            result.bundle_dir,
            expected_method=LINEAR_ID,
            expected_version="vtest",
        )
        == metadata
    )
    expected_sampling = {
        "tuning": {
            "rule": LINEAR_TUNING_SAMPLING_RULE,
            "rng": LINEAR_TUNING_RNG_DESCRIPTION,
            "seed": TRAINING_SEED,
            "max_pixels_per_channel": MAX_LINEAR_TRAIN_PIXELS,
            "available_pixels_per_channel": {"G": 120, "R": 120, "B": 120},
            "sampled_pixels_per_channel": {"G": 120, "R": 120, "B": 120},
        },
        "refit": {
            "rule": LINEAR_REFIT_SAMPLING_RULE,
            "rng": LINEAR_REFIT_RNG_DESCRIPTION,
            "seed": TRAINING_SEED,
            "max_pixels_per_channel": MAX_LINEAR_TRAIN_PIXELS,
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
    assert metadata.predictor.value == LINEAR_ID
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
    assert metadata.tuning["method"] == LINEAR_ID
    assert metadata.tuning["primary_metric"] == PRIMARY_METRIC_ID
    assert metadata.tuning["tie_breakers"] == list(TIE_BREAKER_ORDER)
    assert metadata.tuning["grid_size"] == 3
    assert metadata.tuning["selected_configuration"] == config_best.as_metadata()
    assert metadata.tuning["validation_metrics"] == selected_metrics.as_metadata()
    assert metadata.tuning["grid_results"] == expected_grid_results
    assert metadata.tuning["sampling"] == expected_sampling
    assert metadata.quantization == linear_quantization_metadata()
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["type"] == LINEAR_ID
    assert metadata.architecture["selected_configuration"] == config_best.as_metadata()
    architecture_channels = cast(dict[str, dict[str, object]], metadata.architecture["channels"])
    for channel in CHANNEL_ORDER:
        assert architecture_channels[channel]["context_mode"] == CONTEXT_KMEANS
        assert architecture_channels[channel]["context_count"] == 8
        assert (
            architecture_channels[channel]["feature_contract_version"] == FEATURE_CONTRACT_VERSION
        )
    assert set(metadata.libraries) == {"joblib", "numpy", "scikit-learn"}
    assert all(isinstance(value, str) and value for value in metadata.libraries.values())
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
        method=LINEAR_ID,
        version="vtest",
        schema_version=1,
        channels=metadata.channels,
    )
    loaded_bundle = load_bundle(result.bundle_dir)
    for channel in CHANNEL_ORDER:
        artifact = cast(LinearChannelModel, loaded_bundle.channel(channel))
        np.testing.assert_array_equal(artifact.weights_q16, refit_models[channel].weights_q16)
        np.testing.assert_array_equal(artifact.bias_q16, refit_models[channel].bias_q16)

    second_models_root = tmp_path / "models-second"
    second = pipeline_module.run_linear_training(
        dataset_dir=dataset_dir,
        models_root=second_models_root,
        version="vtest",
        seed=TRAINING_SEED,
        configs=configs,
        progress=None,
    )
    assert second.metadata == metadata
    assert (second_models_root / "linear" / "vtest" / "metadata.json").read_bytes() == (
        result.bundle_dir / "metadata.json"
    ).read_bytes()


def test_run_linear_training_rejects_invalid_arguments_before_dataset_load_fails(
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
        pipeline_module.run_linear_training(
            dataset_dir=tmp_path / "dataset",
            models_root=models_root,
            configs=(),
        )
    with pytest.raises(TypeError, match="LinearConfig"):
        pipeline_module.run_linear_training(
            dataset_dir=tmp_path / "dataset",
            models_root=models_root,
            configs=cast(Any, ("not-a-config",)),
        )
    with pytest.raises(TypeError, match=r"models_root must be a pathlib\.Path"):
        pipeline_module.run_linear_training(
            dataset_dir=tmp_path / "dataset",
            models_root=cast(Path, str(models_root)),
            configs=(_config(),),
        )
    load_mock.assert_not_called()
