import re
from importlib.metadata import PackageNotFoundError, version as installed_version
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.entropy.context import CONTEXT_COUNT, CONTEXT_MODEL_ID
from jpg_compress.format import artifacts as format_artifacts, validate_bundle
from jpg_compress.format.artifacts import compute_bundle_hash, sha256_file
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION
from jpg_compress.predictors.masked_cnn import KERNEL_SIZE, LOSS_L1, LOSS_LAPLACE_NLL
from jpg_compress.predictors.registry import MASKED_CNN_ID
from jpg_compress.training import (
    masked_cnn as training_masked_cnn,
    masked_cnn_pipeline as pipeline_module,
)
from jpg_compress.training.dataset import DatasetImage
from jpg_compress.training.masked_cnn import (
    MASKED_CNN_EARLY_STOPPING_PATIENCE,
    MISSING_TORCH_MESSAGE,
    TRAINING_SEED,
    MaskedCNNChannelFit,
    MaskedCNNConfig,
    enumerate_masked_cnn_configs,
    extract_masked_cnn_channel_data,
    masked_cnn_quantization_metadata,
    predict_masked_cnn_patches,
)
from jpg_compress.training.masked_cnn_pipeline import (
    _assemble_grid_results,
    _evaluate_channel_model,
    _evaluate_grid_channels,
    _fit_and_evaluate_channel,
    _make_validation_hook,
    _prepare_channel_tuning_data,
    _resolve_configs,
    _sample_training_indices,
    _sample_validation_indices,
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
    MASKED_CNN_REFIT_RNG_DESCRIPTION,
    MASKED_CNN_REFIT_SAMPLING_RULE,
    MASKED_CNN_TRAIN_PATCHES_PER_EPOCH,
    MASKED_CNN_TUNING_RNG_DESCRIPTION,
    MASKED_CNN_TUNING_SAMPLING_RULE,
    MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL,
    MASKED_CNN_VALIDATION_RNG_DESCRIPTION,
    MASKED_CNN_VALIDATION_SAMPLING_RULE,
    SPLIT_RNG_DESCRIPTION,
    SPLIT_RULE_DESCRIPTION,
    SPLIT_TRAIN_FRACTION,
    SPLIT_VALIDATION_FRACTION,
    build_dataset_splits,
    masked_cnn_training_sample_stream,
    masked_cnn_validation_sample_stream,
    sample_uniform_indices,
)
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_image,
    build_masked_cnn_channel_model,
    build_masked_cnn_channel_models,
)


def _config(**overrides: Any) -> MaskedCNNConfig:
    base: dict[str, Any] = {
        "layers": 2,
        "hidden_channels": 32,
        "loss": LOSS_L1,
        "learning_rate": 1e-4,
        "batch_size": 2,
        "train_examples_per_channel": 4,
        "validation_examples_per_channel": 1,
        "max_epochs": 1,
    }
    base.update(overrides)
    return MaskedCNNConfig(**base)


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


def _missing_torch(name: str) -> Any:
    raise ModuleNotFoundError("No module named 'torch'", name=name)


def _reported_version(name: str) -> str:
    try:
        return installed_version(name)
    except PackageNotFoundError:
        if name == "torch":
            return "2.14.1"
        raise


class _FakeTorch:
    @staticmethod
    def from_numpy(array: np.ndarray) -> np.ndarray:
        return np.array(array, copy=True)


class _FakeFormatTorch:
    @staticmethod
    def save(artifact: object, path: Path) -> None:
        channel = cast(dict[str, object], artifact)["channel"]
        path.write_bytes(f"fake-torch-artifact:{channel}".encode())


def _install_fake_torch_boundaries(mocker: MockerFixture) -> None:
    mocker.patch.object(training_masked_cnn, "_import_torch", return_value=_FakeTorch)
    mocker.patch.object(format_artifacts, "_import_torch", return_value=_FakeFormatTorch)
    mocker.patch.object(
        training_masked_cnn,
        "installed_version",
        side_effect=_reported_version,
    )
    mocker.patch.object(
        format_artifacts,
        "installed_distribution_version",
        side_effect=_reported_version,
    )


def test_masked_cnn_resolve_configs_defaults_to_full_16_grid_and_selection_helpers_passes() -> None:
    resolved = _resolve_configs(None)
    expected = enumerate_masked_cnn_configs()
    lower = _config(loss=LOSS_L1, learning_rate=1e-4)
    higher = _config(loss=LOSS_LAPLACE_NLL, learning_rate=3e-4)
    model = build_masked_cnn_channel_model("G", layer_count=3, hidden_channels=32, loss=LOSS_L1)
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

    assert len(resolved) == 16
    assert resolved == expected
    assert pipeline_module.masked_cnn_config_sort_key(lower) == (
        LOSS_L1,
        2,
        32,
        1e-4,
        "adamw",
        1e-4,
        2,
        4,
        1,
        1,
        10,
        1.0,
        42,
    )
    assert pipeline_module.masked_cnn_config_sort_key(
        lower
    ) < pipeline_module.masked_cnn_config_sort_key(higher)
    assert pipeline_module.masked_cnn_model_artifact_size_bytes(model) == sum(
        int(layer.weights_q.nbytes) + int(layer.bias_q.nbytes) for layer in model.layers
    )
    assert pipeline_module.masked_cnn_inference_cost(model) == float(
        sum(int(layer.weights_q.size) + int(layer.bias_q.size) for layer in model.layers)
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
    selected = select_best_grid_result(
        results,
        config_key=pipeline_module.masked_cnn_config_sort_key,
    )
    selected_reversed = select_best_grid_result(
        list(reversed(results)),
        config_key=pipeline_module.masked_cnn_config_sort_key,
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
    assembled = _assemble_grid_results((lower, higher), channel_results)

    assert len(assembled) == 2
    assert assembled[0].config == lower
    assert assembled[0].validation_metrics.entropy == pytest.approx((0.5 + 0.2 + 0.3) / 3.0)
    assert assembled[0].validation_metrics.mae == pytest.approx(2.0)
    assert assembled[0].validation_metrics.sample_count == 30
    assert assembled[0].artifact_size_bytes == 33
    assert assembled[0].inference_cost == 4.5
    assert assembled[1].validation_metrics.entropy == pytest.approx(1.0)
    assert assembled[1].artifact_size_bytes == 63
    assert assembled[1].inference_cost == 7.5


def test_sample_masked_cnn_indices_uses_limits_splits_and_isolated_streams_passes(
    mocker: MockerFixture,
) -> None:
    splits = build_dataset_splits([30] * 4, seed=TRAINING_SEED)
    config = _config(
        learning_rate=1e-4,
        train_examples_per_channel=40,
        validation_examples_per_channel=7,
    )
    other_config = _config(
        learning_rate=3e-4,
        train_examples_per_channel=40,
        validation_examples_per_channel=7,
    )
    channel_index = 1
    spy = mocker.spy(pipeline_module, "sample_uniform_indices")

    training = _sample_training_indices(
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
        stream=masked_cnn_training_sample_stream(
            channel_index,
            config=config,
            refit=False,
        ),
    )
    assert sum(int(array.size) for array in training) == 40
    for array, split in zip(training, splits, strict=True):
        assert array.dtype == np.int64
        assert np.all(np.diff(array) > 0)
        assert bool(np.all(np.isin(array, split.train_indices)))
        assert np.intersect1d(array, split.validation_indices).size == 0

    repeated = _sample_training_indices(
        splits,
        channel_index,
        config,
        refit=False,
        seed=TRAINING_SEED,
    )
    other_channel = _sample_training_indices(
        splits,
        channel_index + 1,
        config,
        refit=False,
        seed=TRAINING_SEED,
    )
    other_configuration = _sample_training_indices(
        splits,
        channel_index,
        other_config,
        refit=False,
        seed=TRAINING_SEED,
    )
    for left, right in zip(training, repeated, strict=True):
        np.testing.assert_array_equal(left, right)
    assert not np.array_equal(np.concatenate(training), np.concatenate(other_channel))
    assert not np.array_equal(np.concatenate(training), np.concatenate(other_configuration))

    spy.reset_mock()
    validation = _sample_validation_indices(
        splits,
        channel_index,
        config,
        seed=TRAINING_SEED,
    )

    spy.assert_called_once_with(
        [split.validation_count for split in splits],
        limit=7,
        seed=TRAINING_SEED,
        stream=masked_cnn_validation_sample_stream(channel_index, config=config),
    )
    assert sum(int(array.size) for array in validation) == 7
    for array, split in zip(validation, splits, strict=True):
        assert bool(np.all(np.isin(array, split.validation_indices)))
        assert np.intersect1d(array, split.train_indices).size == 0
    validation_repeated = _sample_validation_indices(
        splits,
        channel_index,
        config,
        seed=TRAINING_SEED,
    )
    validation_other_config = _sample_validation_indices(
        splits,
        channel_index,
        other_config,
        seed=TRAINING_SEED,
    )
    for left, right in zip(validation, validation_repeated, strict=True):
        np.testing.assert_array_equal(left, right)
    assert not np.array_equal(
        np.concatenate(validation),
        np.concatenate(validation_other_config),
    )

    spy.reset_mock()
    refit = _sample_training_indices(
        splits,
        channel_index,
        config,
        refit=True,
        seed=TRAINING_SEED,
    )

    spy.assert_called_once_with(
        [split.pixel_count for split in splits],
        limit=40,
        seed=TRAINING_SEED,
        stream=masked_cnn_training_sample_stream(
            channel_index,
            config=config,
            refit=True,
        ),
    )
    assert sum(int(array.size) for array in refit) == 40
    for array, split in zip(refit, splits, strict=True):
        assert bool(np.all(array >= 0))
        assert bool(np.all(array < split.pixel_count))

    oversized = _config(
        train_examples_per_channel=250_000,
        validation_examples_per_channel=25_000,
    )
    spy.reset_mock()
    _sample_training_indices(splits, channel_index, oversized, refit=False, seed=TRAINING_SEED)
    spy.assert_called_once_with(
        [split.train_count for split in splits],
        limit=MASKED_CNN_TRAIN_PATCHES_PER_EPOCH,
        seed=TRAINING_SEED,
        stream=masked_cnn_training_sample_stream(
            channel_index,
            config=oversized,
            refit=False,
        ),
    )
    spy.reset_mock()
    _sample_validation_indices(splits, channel_index, oversized, seed=TRAINING_SEED)
    spy.assert_called_once_with(
        [split.validation_count for split in splits],
        limit=MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL,
        seed=TRAINING_SEED,
        stream=masked_cnn_validation_sample_stream(channel_index, config=oversized),
    )


def test_masked_cnn_validation_hook_and_fit_forward_deployment_metrics_with_patience_10_passes(
    mocker: MockerFixture,
) -> None:
    images = _dataset(count=2, height=3, width=4, seed=DEFAULT_SEED)
    splits = build_dataset_splits([12] * 2, seed=TRAINING_SEED)
    config = enumerate_masked_cnn_configs()[0]
    data = _prepare_channel_tuning_data(images, splits, 0, config, seed=TRAINING_SEED)
    model = build_masked_cnn_channel_model("G", layer_count=2, hidden_channels=4, loss=LOSS_L1)
    other_model = build_masked_cnn_channel_model(
        "G",
        layer_count=2,
        hidden_channels=4,
        loss=LOSS_L1,
        seed=DEFAULT_SEED + 17,
    )

    expected_predictions = predict_masked_cnn_patches(model, data.validation_patches)
    residuals = data.validation_actual - expected_predictions
    expected_metrics = ChannelValidationMetrics(
        channel="G",
        entropy=conditional_residual_entropy(residuals, data.validation_contexts),
        mae=mean_absolute_error(residuals),
        sample_count=int(residuals.size),
    )
    metrics = _evaluate_channel_model(model, data)
    hook = _make_validation_hook(data)
    hook_metrics = cast(tuple[float, ...], hook(model))
    other_predictions = predict_masked_cnn_patches(other_model, data.validation_patches)
    other_residuals = data.validation_actual - other_predictions
    other_expected = (
        conditional_residual_entropy(other_residuals, data.validation_contexts),
        mean_absolute_error(other_residuals),
    )
    other_hook_metrics = cast(tuple[float, ...], hook(other_model))

    assert data.train_patches.shape == (22, 1, KERNEL_SIZE, KERNEL_SIZE)
    assert data.validation_patches.shape == (2, 1, KERNEL_SIZE, KERNEL_SIZE)
    assert data.validation_actual.shape == (2,)
    assert data.validation_contexts.shape == (2,)
    assert metrics == expected_metrics
    assert hook_metrics[0] == pytest.approx(expected_metrics.entropy, abs=1e-12)
    assert hook_metrics[1] == pytest.approx(expected_metrics.mae, abs=1e-12)
    assert other_hook_metrics[0] == pytest.approx(other_expected[0], abs=1e-12)
    assert other_hook_metrics[1] == pytest.approx(other_expected[1], abs=1e-12)
    assert config.early_stopping_patience == MASKED_CNN_EARLY_STOPPING_PATIENCE == 10
    assert config.as_metadata()["early_stopping_patience"] == 10

    captured: dict[str, Any] = {}

    def fake_fit(
        train_patches: np.ndarray,
        train_targets: np.ndarray,
        validation_patches: np.ndarray,
        validation_targets: np.ndarray,
        *,
        channel: str,
        config: MaskedCNNConfig,
        validation_metric_hook: Any,
    ) -> MaskedCNNChannelFit:
        captured.update(
            {
                "train_patches": train_patches,
                "train_targets": train_targets,
                "validation_patches": validation_patches,
                "validation_targets": validation_targets,
                "channel": channel,
                "config": config,
                "validation_metric_hook": validation_metric_hook,
            }
        )
        return MaskedCNNChannelFit(model=model, metadata={"channel": channel})

    mocker.patch.object(pipeline_module, "fit_masked_cnn_channel", side_effect=fake_fit)

    fit, evaluated = _fit_and_evaluate_channel("G", config, data)

    assert captured["channel"] == "G"
    assert captured["config"] == config
    assert captured["config"].early_stopping_patience == 10
    np.testing.assert_array_equal(captured["train_patches"], data.train_patches)
    np.testing.assert_array_equal(captured["train_targets"], data.train_targets)
    np.testing.assert_array_equal(captured["validation_patches"], data.validation_patches)
    np.testing.assert_array_equal(captured["validation_targets"], data.validation_targets)
    assert callable(captured["validation_metric_hook"])
    forwarded_metrics = captured["validation_metric_hook"](other_model)
    assert forwarded_metrics[0] == pytest.approx(other_expected[0], abs=1e-12)
    assert forwarded_metrics[1] == pytest.approx(other_expected[1], abs=1e-12)
    assert fit.model is model
    assert evaluated == expected_metrics


def test_masked_cnn_evaluate_grid_sampling_is_order_independent_and_isolated_per_config_passes(
    mocker: MockerFixture,
) -> None:
    images = _dataset(count=3, height=4, width=4, seed=DEFAULT_SEED)
    splits = build_dataset_splits([16] * 3, seed=TRAINING_SEED)
    configs = (
        _config(
            learning_rate=1e-4, train_examples_per_channel=5, validation_examples_per_channel=2
        ),
        _config(
            learning_rate=3e-4, train_examples_per_channel=5, validation_examples_per_channel=2
        ),
    )
    models = build_masked_cnn_channel_models(layer_count=2, hidden_channels=4, loss=LOSS_L1)
    captured: list[dict[str, Any]] = []

    def fake_fit(
        train_patches: np.ndarray,
        train_targets: np.ndarray,
        validation_patches: np.ndarray,
        validation_targets: np.ndarray,
        *,
        channel: str,
        config: MaskedCNNConfig,
        validation_metric_hook: Any,
    ) -> MaskedCNNChannelFit:
        captured.append(
            {
                "train_patches": train_patches.copy(),
                "train_targets": train_targets.copy(),
                "validation_patches": validation_patches.copy(),
                "validation_targets": validation_targets.copy(),
                "channel": channel,
                "config": config,
                "validation_metric_hook": validation_metric_hook,
            }
        )
        return MaskedCNNChannelFit(model=models[channel], metadata={"channel": channel})

    mocker.patch.object(pipeline_module, "fit_masked_cnn_channel", side_effect=fake_fit)

    forward = _evaluate_grid_channels(
        images,
        splits,
        configs,
        seed=TRAINING_SEED,
        progress=None,
    )
    forward_capture = {
        (entry["channel"], entry["config"]): (
            entry["train_patches"],
            entry["train_targets"],
            entry["validation_patches"],
            entry["validation_targets"],
        )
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
        (entry["channel"], entry["config"]): (
            entry["train_patches"],
            entry["train_targets"],
            entry["validation_patches"],
            entry["validation_targets"],
        )
        for entry in captured
    }

    expected_keys = {(channel, config) for channel in CHANNEL_ORDER for config in configs}
    assert set(forward_capture) == expected_keys
    assert set(reversed_capture) == expected_keys
    for key in expected_keys:
        for index in range(4):
            np.testing.assert_array_equal(forward_capture[key][index], reversed_capture[key][index])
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
    assert forward["G"][0][0].sample_count == 2
    assert forward["G"][0][1] == pipeline_module.masked_cnn_model_artifact_size_bytes(models["G"])
    assert forward["G"][0][2] == pipeline_module.masked_cnn_inference_cost(models["G"])


def test_run_masked_cnn_training_selects_g_r_b_average_refits_all_pixels_and_writes_metadata_passes(  # noqa: PLR0915 - one scenario pins selection, refit and full metadata
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    images = _dataset(count=24, height=2, width=3, seed=DEFAULT_SEED)
    config_g_best = _config(loss=LOSS_L1, learning_rate=1e-4)
    config_best = _config(loss=LOSS_L1, learning_rate=3e-4)
    config_c = _config(loss=LOSS_LAPLACE_NLL, learning_rate=1e-4)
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
    refit_models = build_masked_cnn_channel_models(
        layer_count=2,
        hidden_channels=32,
        loss=LOSS_L1,
    )
    refit_calls: list[dict[str, Any]] = []

    def fake_fit(
        train_patches: np.ndarray,
        train_targets: np.ndarray,
        validation_patches: np.ndarray,
        validation_targets: np.ndarray,
        *,
        channel: str,
        config: MaskedCNNConfig,
        validation_metric_hook: Any,
    ) -> MaskedCNNChannelFit:
        refit_calls.append(
            {
                "train_patches": train_patches.copy(),
                "train_targets": train_targets.copy(),
                "validation_patches": validation_patches.copy(),
                "validation_targets": validation_targets.copy(),
                "channel": channel,
                "config": config,
                "validation_metric_hook": validation_metric_hook,
            }
        )
        return MaskedCNNChannelFit(model=refit_models[channel], metadata={"channel": channel})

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
    mocker.patch.object(pipeline_module, "require_torch", return_value=None)
    mocker.patch.object(pipeline_module, "fit_masked_cnn_channel", side_effect=fake_fit)
    _install_fake_torch_boundaries(mocker)

    result = pipeline_module.run_masked_cnn_training(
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
    expected_splits = build_dataset_splits([6] * 24, seed=TRAINING_SEED)
    assert len(split_call) == 24
    for actual_split, expected_split in zip(split_call, expected_splits, strict=True):
        np.testing.assert_array_equal(
            actual_split.validation_indices,
            expected_split.validation_indices,
        )
        np.testing.assert_array_equal(actual_split.train_indices, expected_split.train_indices)

    assert [entry["channel"] for entry in refit_calls] == list(CHANNEL_ORDER)
    for channel_index in range(len(CHANNEL_ORDER)):
        refit_call = refit_calls[channel_index]
        assert refit_call["config"] == config_best
        assert callable(refit_call["validation_metric_hook"])
        expected_train_positions = sample_uniform_indices(
            [6] * 24,
            limit=4,
            seed=TRAINING_SEED,
            stream=masked_cnn_training_sample_stream(
                channel_index,
                config=config_best,
                refit=True,
            ),
        )
        expected_validation_positions = sample_uniform_indices(
            [1] * 24,
            limit=1,
            seed=TRAINING_SEED,
            stream=masked_cnn_validation_sample_stream(channel_index, config=config_best),
        )
        expected_train_patches: list[np.ndarray] = []
        expected_train_targets: list[np.ndarray] = []
        expected_validation_patches: list[np.ndarray] = []
        expected_validation_targets: list[np.ndarray] = []
        for image, split, train_positions, validation_positions in zip(
            images,
            expected_splits,
            expected_train_positions,
            expected_validation_positions,
            strict=True,
        ):
            patches, targets = extract_masked_cnn_channel_data(image.image, channel_index)
            train_pixel_indices = np.asarray(train_positions, dtype=np.int64)
            validation_pixel_indices = split.validation_indices[validation_positions]
            expected_train_patches.append(patches[train_pixel_indices])
            expected_train_targets.append(targets[train_pixel_indices])
            expected_validation_patches.append(patches[validation_pixel_indices])
            expected_validation_targets.append(targets[validation_pixel_indices])
        assert refit_call["train_patches"].shape == (4, channel_index + 1, KERNEL_SIZE, KERNEL_SIZE)
        assert refit_call["train_targets"].shape == (4,)
        assert refit_call["validation_patches"].shape == (
            1,
            channel_index + 1,
            KERNEL_SIZE,
            KERNEL_SIZE,
        )
        assert refit_call["validation_targets"].shape == (1,)
        np.testing.assert_array_equal(
            refit_call["train_patches"],
            np.concatenate(expected_train_patches, axis=0),
        )
        np.testing.assert_array_equal(
            refit_call["train_targets"],
            np.concatenate(expected_train_targets, axis=0),
        )
        np.testing.assert_array_equal(
            refit_call["validation_patches"],
            np.concatenate(expected_validation_patches, axis=0),
        )
        np.testing.assert_array_equal(
            refit_call["validation_targets"],
            np.concatenate(expected_validation_targets, axis=0),
        )

    selected_metrics = ValidationMetrics.from_channels(
        {channel: channel_results[channel][1][0] for channel in CHANNEL_ORDER}
    )
    assert result.selected_config == config_best
    assert result.validation_metrics.entropy == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert result.validation_metrics.mae == pytest.approx(3.0, abs=1e-12)
    assert result.validation_metrics.sample_count == 72
    assert result.validation_metrics.as_metadata() == selected_metrics.as_metadata()
    assert len(result.grid_results) == 3
    assert tuple(item.config for item in result.grid_results) == configs
    assert result.bundle_dir == models_root / MASKED_CNN_ID / "vtest"
    assert any("Selected masked_cnn configuration" in message for message in progress_messages)
    assert any("Validated bundle" in message for message in progress_messages)
    for channel in CHANNEL_ORDER:
        np.testing.assert_array_equal(
            result.models[channel].layers[0].weights_q,
            refit_models[channel].layers[0].weights_q,
        )

    metadata = result.metadata
    assert (
        validate_bundle(
            result.bundle_dir,
            expected_method=MASKED_CNN_ID,
            expected_version="vtest",
        )
        == metadata
    )
    expected_sampling = {
        "tuning": {
            "rule": MASKED_CNN_TUNING_SAMPLING_RULE,
            "rng": MASKED_CNN_TUNING_RNG_DESCRIPTION,
            "seed": TRAINING_SEED,
            "max_pixels_per_channel": 4,
            "available_pixels_per_channel": {"G": 120, "R": 120, "B": 120},
            "sampled_pixels_per_channel": {"G": 4, "R": 4, "B": 4},
        },
        "validation": {
            "rule": MASKED_CNN_VALIDATION_SAMPLING_RULE,
            "rng": MASKED_CNN_VALIDATION_RNG_DESCRIPTION,
            "seed": TRAINING_SEED,
            "max_pixels_per_channel": 1,
            "available_pixels_per_channel": {"G": 24, "R": 24, "B": 24},
            "sampled_pixels_per_channel": {"G": 1, "R": 1, "B": 1},
        },
        "refit": {
            "rule": MASKED_CNN_REFIT_SAMPLING_RULE,
            "rng": MASKED_CNN_REFIT_RNG_DESCRIPTION,
            "seed": TRAINING_SEED,
            "max_pixels_per_channel": 4,
            "available_pixels_per_channel": {"G": 144, "R": 144, "B": 144},
            "sampled_pixels_per_channel": {"G": 4, "R": 4, "B": 4},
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
    assert metadata.predictor.value == MASKED_CNN_ID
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
    assert metadata.tuning["method"] == MASKED_CNN_ID
    assert metadata.tuning["primary_metric"] == PRIMARY_METRIC_ID
    assert metadata.tuning["tie_breakers"] == list(TIE_BREAKER_ORDER)
    assert metadata.tuning["grid_size"] == 3
    assert metadata.tuning["selected_configuration"] == config_best.as_metadata()
    assert metadata.tuning["validation_metrics"] == selected_metrics.as_metadata()
    assert metadata.tuning["grid_results"] == expected_grid_results
    assert metadata.tuning["sampling"] == expected_sampling
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["type"] == MASKED_CNN_ID
    assert metadata.architecture["selected_configuration"] == config_best.as_metadata()
    assert metadata.architecture["validation_context_model"] == CONTEXT_MODEL_ID
    assert metadata.architecture["validation_context_count"] == CONTEXT_COUNT
    assert metadata.architecture["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["layers"] == 2
    assert metadata.architecture["hidden_channels"] == 32
    assert metadata.architecture["loss"] == LOSS_L1
    assert metadata.architecture["hyperparameters"] == config_best.as_metadata()
    architecture_channels = cast(dict[str, dict[str, object]], metadata.architecture["channels"])
    assert set(architecture_channels) == set(CHANNEL_ORDER)
    for channel in CHANNEL_ORDER:
        assert architecture_channels[channel]["layers"] == 2
        assert architecture_channels[channel]["hidden_channels"] == 32
    expected_quantization = masked_cnn_quantization_metadata()
    for key, value in expected_quantization.items():
        assert metadata.quantization[key] == value
    per_channel_scales = cast(
        dict[str, dict[str, object]],
        metadata.quantization["per_channel_scales"],
    )
    assert set(per_channel_scales) == set(CHANNEL_ORDER)
    for channel in CHANNEL_ORDER:
        channel_model = refit_models[channel]
        layer_scales = [
            {"numerator": layer.input_scale.numerator, "denominator": layer.input_scale.denominator}
            for layer in channel_model.layers
        ]
        last_scale = channel_model.layers[-1].output_scale
        expected_activations = [
            *layer_scales,
            {"numerator": last_scale.numerator, "denominator": last_scale.denominator},
        ]
        expected_weights = [
            {
                "numerator": layer.weight_scale.numerator,
                "denominator": layer.weight_scale.denominator,
            }
            for layer in channel_model.layers
        ]
        assert per_channel_scales[channel] == {
            "activation_scales": expected_activations,
            "weight_scales": expected_weights,
        }
    assert metadata.libraries == {
        "numpy": _reported_version("numpy"),
        "torch": _reported_version("torch"),
    }
    assert {path.name for path in result.bundle_dir.iterdir()} == {
        "G.pt",
        "R.pt",
        "B.pt",
        "metadata.json",
    }
    for channel in CHANNEL_ORDER:
        entry = metadata.channels[channel]
        artifact_path = result.bundle_dir / entry.filename
        assert entry.filename == f"{channel}.pt"
        assert entry.sha256 == sha256_file(artifact_path)
    assert metadata.bundle_hash == compute_bundle_hash(
        method=MASKED_CNN_ID,
        version="vtest",
        schema_version=1,
        channels=metadata.channels,
    )

    second_models_root = tmp_path / "models-second"
    second = pipeline_module.run_masked_cnn_training(
        dataset_dir=dataset_dir,
        models_root=second_models_root,
        version="vtest",
        seed=TRAINING_SEED,
        configs=configs,
        progress=None,
    )
    assert second.metadata == metadata
    assert (second_models_root / MASKED_CNN_ID / "vtest" / "metadata.json").read_bytes() == (
        result.bundle_dir / "metadata.json"
    ).read_bytes()


def test_run_masked_cnn_training_missing_torch_fails_before_dataset_load_passes(
    tmp_path: Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_mock = mocker.patch.object(
        pipeline_module,
        "load_kodak_dataset",
        side_effect=AssertionError("dataset must not be loaded"),
    )
    monkeypatch.setattr(training_masked_cnn, "import_module", _missing_torch)

    with pytest.raises(ImportError, match=re.escape(MISSING_TORCH_MESSAGE)) as exc_info:
        pipeline_module.run_masked_cnn_training(
            dataset_dir=tmp_path / "dataset",
            models_root=tmp_path / "models",
            configs=(_config(),),
        )

    assert "uv sync --group models" in str(exc_info.value)
    load_mock.assert_not_called()


def test_run_masked_cnn_training_rejects_invalid_arguments_before_torch_or_dataset_fails(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    load_mock = mocker.patch.object(
        pipeline_module,
        "load_kodak_dataset",
        side_effect=AssertionError("dataset must not be loaded"),
    )
    require_mock = mocker.patch.object(
        pipeline_module,
        "require_torch",
        side_effect=AssertionError("torch must not be checked"),
    )
    models_root = tmp_path / "models"

    with pytest.raises(ValueError, match="at least one grid configuration"):
        pipeline_module.run_masked_cnn_training(
            dataset_dir=tmp_path / "dataset",
            models_root=models_root,
            configs=(),
        )
    with pytest.raises(TypeError, match="MaskedCNNConfig"):
        pipeline_module.run_masked_cnn_training(
            dataset_dir=tmp_path / "dataset",
            models_root=models_root,
            configs=cast(Any, ("not-a-config",)),
        )
    with pytest.raises(TypeError, match=r"models_root must be a pathlib\.Path"):
        pipeline_module.run_masked_cnn_training(
            dataset_dir=tmp_path / "dataset",
            models_root=cast(Path, str(models_root)),
            configs=(_config(),),
        )
    load_mock.assert_not_called()
    require_mock.assert_not_called()
