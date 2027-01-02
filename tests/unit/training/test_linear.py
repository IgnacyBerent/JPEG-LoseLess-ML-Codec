from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.format import load_bundle, validate_bundle
from jpg_compress.format.artifacts import DEFAULT_VERSION, load_channel_artifact
from jpg_compress.predictors.features import (
    FEATURE_CONTRACT_VERSION,
    feature_names,
)
from jpg_compress.predictors.linear import (
    CONTEXT_KMEANS,
    CONTEXT_QUANTIZED_GRADIENTS,
    GRADIENT_DEAD_ZONE,
    Q16_FRACTIONAL_BITS,
    Q16_STORAGE_BITS,
    LinearChannelModel,
    LinearPredictor,
    _predict_scalar,
)
from jpg_compress.predictors.loco_i import LocoIPredictor
from jpg_compress.training import linear as training_linear
from jpg_compress.training.linear import (
    IRLS_EPSILON,
    IRLS_ITERATIONS,
    KMEANS_MAX_ITER,
    LINEAR_LOSSES,
    LOSS_IRLS_L1,
    LOSS_L2_RIDGE,
    QUANTIZATION_METADATA_FORMAT,
    RIDGE_ALPHAS,
    TRAINING_SEED,
    LinearBundleProvenance,
    LinearConfig,
    enumerate_linear_configs,
    fit_linear_channel,
    linear_quantization_metadata,
    quantize_q16,
    save_linear_bundle,
)
from jpg_compress.utils.pixels import iter_channel_traversal
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_image,
    build_linear_channel_models,
    build_linear_training_samples,
)

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _config(**overrides: Any) -> LinearConfig:
    base: dict[str, Any] = {
        "context_mode": CONTEXT_QUANTIZED_GRADIENTS,
        "context_count": 4,
        "alpha": 0.1,
        "loss": LOSS_L2_RIDGE,
    }
    base.update(overrides)
    return LinearConfig(**base)


def test_grid_constants_and_80_configurations_are_enumerable_and_unique_passes() -> None:
    configs = enumerate_linear_configs()
    expected_dimensions = {
        (mode, count, alpha, loss)
        for mode in (CONTEXT_QUANTIZED_GRADIENTS, CONTEXT_KMEANS)
        for count in (4, 8, 16, 32)
        for alpha in (1e-6, 1e-3, 1e-1, 1.0, 10.0)
        for loss in (LOSS_L2_RIDGE, LOSS_IRLS_L1)
    }

    assert TRAINING_SEED == 42
    assert KMEANS_MAX_ITER == 100
    assert IRLS_ITERATIONS == 10
    assert IRLS_EPSILON == 1e-3
    assert RIDGE_ALPHAS == (1e-6, 1e-3, 1e-1, 1.0, 10.0)
    assert LINEAR_LOSSES == ("l2_ridge", "irls_l1")
    assert QUANTIZATION_METADATA_FORMAT == "q16.16"
    assert len(configs) == 80
    assert len(set(configs)) == 80
    actual_dimensions = {
        (config.context_mode, config.context_count, config.alpha, config.loss) for config in configs
    }
    assert actual_dimensions == expected_dimensions
    assert all(config.seed == 42 for config in configs)
    assert all(config.irls_iterations == 10 for config in configs)
    assert all(config.irls_epsilon == 1e-3 for config in configs)

    seeded = enumerate_linear_configs(seed=7)
    assert len(seeded) == 80
    assert all(config.seed == 7 for config in seeded)
    assert [(c.context_mode, c.context_count, c.alpha, c.loss) for c in seeded] == [
        (c.context_mode, c.context_count, c.alpha, c.loss) for c in configs
    ]


def test_config_metadata_and_quantization_metadata_are_deterministic_passes() -> None:
    config = enumerate_linear_configs()[0]
    metadata = config.as_metadata()

    assert metadata == {
        "context_construction": config.context_mode,
        "context_count": config.context_count,
        "alpha": config.alpha,
        "loss": config.loss,
        "seed": config.seed,
        "irls_iterations": config.irls_iterations,
        "irls_epsilon": config.irls_epsilon,
    }
    quantization = linear_quantization_metadata()
    assert quantization == {
        "format": "q16.16",
        "fractional_bits": 16,
        "storage_bits": 32,
        "weights_dtype": "int32",
        "bias_dtype": "int32",
        "accumulator": "int64",
        "rounding": "round-half-away-from-zero",
        "saturation": "signed_int32",
    }
    first_copy = linear_quantization_metadata()
    first_copy["format"] = "mutated"
    assert linear_quantization_metadata() == quantization
    assert Q16_FRACTIONAL_BITS == 16
    assert Q16_STORAGE_BITS == 32


@pytest.mark.parametrize(
    ("overrides", "error", "fragment"),
    [
        ({"context_mode": "bogus"}, ValueError, "Unsupported context mode"),
        ({"context_count": 0}, ValueError, "Context count must be positive"),
        ({"context_count": True}, ValueError, "Context count must be positive"),
        ({"alpha": 0.0}, ValueError, "Ridge alpha must be finite and positive"),
        ({"alpha": float("nan")}, ValueError, "Ridge alpha must be finite and positive"),
        ({"alpha": float("inf")}, ValueError, "Ridge alpha must be finite and positive"),
        ({"loss": "huber"}, ValueError, "Unsupported loss"),
        ({"seed": True}, TypeError, "Seed must be an integer"),
        ({"seed": "42"}, TypeError, "Seed must be an integer"),
        ({"irls_iterations": 0}, ValueError, "IRLS iterations must be positive"),
        ({"irls_iterations": True}, ValueError, "IRLS iterations must be positive"),
        ({"irls_epsilon": 0.0}, ValueError, "IRLS epsilon must be finite and positive"),
        ({"irls_epsilon": float("nan")}, ValueError, "IRLS epsilon must be finite and positive"),
    ],
    ids=[
        "context-mode",
        "context-zero",
        "context-bool",
        "alpha-zero",
        "alpha-nan",
        "alpha-inf",
        "loss",
        "seed-bool",
        "seed-string",
        "irls-iterations-zero",
        "irls-iterations-bool",
        "irls-epsilon-zero",
        "irls-epsilon-nan",
    ],
)
def test_linear_config_validation_rejects_invalid_parameters_fails(
    overrides: dict[str, Any],
    error: type[Exception],
    fragment: str,
) -> None:
    with pytest.raises(error, match=fragment):
        _config(**overrides)


def test_quantize_q16_rounds_half_away_and_saturates_signed_int32_passes() -> None:
    cases = (
        (0.0, 0),
        (1.0, 65536),
        (-1.0, -65536),
        (0.5, 32768),
        (-0.5, -32768),
        (1 / 131072, 1),
        (-1 / 131072, -1),
        (3 / 131072, 2),
        (-3 / 131072, -2),
        (1 / 3, 21845),
        (-1 / 3, -21845),
        (40000.0, _INT32_MAX),
        (-40000.0, _INT32_MIN),
    )
    for value, expected in cases:
        quantized = quantize_q16(value)
        assert type(quantized) is int
        assert quantized == expected
        assert _INT32_MIN <= quantized <= _INT32_MAX

    for non_finite in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="Cannot quantize non-finite value"):
            quantize_q16(non_finite)


@pytest.mark.parametrize(
    ("context_mode", "loss"),
    [
        (CONTEXT_QUANTIZED_GRADIENTS, LOSS_L2_RIDGE),
        (CONTEXT_QUANTIZED_GRADIENTS, LOSS_IRLS_L1),
        (CONTEXT_KMEANS, LOSS_L2_RIDGE),
        (CONTEXT_KMEANS, LOSS_IRLS_L1),
    ],
    ids=["gradients-l2", "gradients-l1", "kmeans-l2", "kmeans-l1"],
)
def test_fit_linear_channel_is_deterministic_for_fixed_samples_and_seed_passes(
    context_mode: str,
    loss: str,
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED)
    features, targets = build_linear_training_samples(image, "G")
    config = _config(context_mode=context_mode, loss=loss, context_count=4, alpha=0.1)

    first = fit_linear_channel(features, targets, channel="G", config=config)
    second = fit_linear_channel(features, targets, channel="G", config=config)

    assert first.metadata == second.metadata
    assert first.metadata["channel"] == "G"
    assert first.metadata["predictor"] == "linear"
    assert first.metadata["selected_hyperparameters"] == config.as_metadata()
    assert first.metadata["quantization"] == linear_quantization_metadata()
    assert first.metadata["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    assert first.metadata["context_contract_version"] == "v1"
    assert first.metadata["sample_count"] == int(features.shape[0])
    counts = cast(list[int], first.metadata["context_sample_counts"])
    assert len(counts) == 4
    assert sum(counts) == int(features.shape[0])
    assert first.model.weights_q16.dtype == np.int32
    assert first.model.bias_q16.dtype == np.int32
    assert first.model.weights_q16.shape == (4, len(feature_names(0)))
    assert first.model.bias_q16.shape == (4,)
    np.testing.assert_array_equal(first.model.weights_q16, second.model.weights_q16)
    np.testing.assert_array_equal(first.model.bias_q16, second.model.bias_q16)
    if context_mode == CONTEXT_KMEANS:
        assert first.model.centers is not None
        assert first.model.centers.dtype == np.int64
        assert second.model.centers is not None
        np.testing.assert_array_equal(first.model.centers, second.model.centers)
    else:
        assert first.model.centers is None
    assert first.model.gradient_dead_zone == GRADIENT_DEAD_ZONE
    assert first.model.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert first.model.context_contract_version == "v1"

    predictions = [
        _predict_scalar(first.model, tuple(int(value) for value in row), bit_depth=8)
        for row in features
    ]
    assert len(predictions) == features.shape[0]
    assert all(0 <= prediction <= 255 for prediction in predictions)


def test_fit_linear_channel_supports_all_alphas_and_losses_and_respects_parameters_passes() -> None:
    feature_count = len(feature_names(0))
    features = np.zeros((16, feature_count), dtype=np.int64)
    features[:, 0] = np.arange(16, dtype=np.int64)
    targets = features[:, 0] * 3 - 5
    scores_l2: dict[float, int] = {}
    scores_l1: dict[float, int] = {}
    for alpha in RIDGE_ALPHAS:
        l2_fit = fit_linear_channel(
            features,
            targets,
            channel="G",
            config=_config(alpha=alpha, loss=LOSS_L2_RIDGE),
        )
        l1_fit = fit_linear_channel(
            features,
            targets,
            channel="G",
            config=_config(alpha=alpha, loss=LOSS_IRLS_L1),
        )
        for fit in (l2_fit, l1_fit):
            assert fit.model.weights_q16.dtype == np.int32
            assert fit.model.bias_q16.dtype == np.int32
            selected_l2 = cast(dict[str, Any], fit.metadata["selected_hyperparameters"])
            assert selected_l2["alpha"] == alpha
            prediction = _predict_scalar(
                fit.model,
                tuple(int(value) for value in features[0]),
                bit_depth=8,
            )
            assert 0 <= prediction <= 255
        scores_l2[alpha] = int(np.abs(l2_fit.model.weights_q16.astype(np.int64)).sum())
        scores_l1[alpha] = int(np.abs(l1_fit.model.weights_q16.astype(np.int64)).sum())
        l2_selected = cast(dict[str, Any], l2_fit.metadata["selected_hyperparameters"])
        l1_selected = cast(dict[str, Any], l1_fit.metadata["selected_hyperparameters"])
        assert l2_selected["loss"] == LOSS_L2_RIDGE
        assert l1_selected["loss"] == LOSS_IRLS_L1

    assert scores_l2[10.0] < scores_l2[1e-6]
    assert scores_l1[10.0] < scores_l1[1e-6]
    outlier_targets = np.asarray(targets, dtype=np.int64)
    outlier_targets[-1] += 200
    l2_fit = fit_linear_channel(
        features,
        outlier_targets,
        channel="G",
        config=_config(alpha=0.1, loss=LOSS_L2_RIDGE),
    )
    l1_fit = fit_linear_channel(
        features,
        outlier_targets,
        channel="G",
        config=_config(alpha=0.1, loss=LOSS_IRLS_L1),
    )
    assert not (
        np.array_equal(l2_fit.model.weights_q16, l1_fit.model.weights_q16)
        and np.array_equal(l2_fit.model.bias_q16, l1_fit.model.bias_q16)
    )


def test_fit_irls_l1_runs_configured_iterations_and_respects_epsilon_passes(
    mocker: MockerFixture,
) -> None:
    feature_count = len(feature_names(0))
    features = np.zeros((12, feature_count), dtype=np.int64)
    features[:, 0] = np.arange(1, 13, dtype=np.int64)
    targets = np.asarray([0] * 11 + [100], dtype=np.int64)
    spy = mocker.spy(training_linear, "_fit_ridge")

    fit = fit_linear_channel(
        features,
        targets,
        channel="G",
        config=_config(loss=LOSS_IRLS_L1, irls_iterations=10, irls_epsilon=1e-3),
    )
    assert spy.call_count == 10
    selected = cast(dict[str, Any], fit.metadata["selected_hyperparameters"])
    assert selected["irls_iterations"] == 10
    assert selected["irls_epsilon"] == 1e-3

    spy.reset_mock()
    fit_linear_channel(
        features,
        targets,
        channel="G",
        config=_config(loss=LOSS_IRLS_L1, irls_iterations=3, irls_epsilon=1e-3),
    )
    assert spy.call_count == 3

    small_epsilon = fit_linear_channel(
        features,
        targets,
        channel="G",
        config=_config(loss=LOSS_IRLS_L1, irls_iterations=10, irls_epsilon=1e-3),
    )
    large_epsilon = fit_linear_channel(
        features,
        targets,
        channel="G",
        config=_config(loss=LOSS_IRLS_L1, irls_iterations=10, irls_epsilon=1000.0),
    )
    assert not (
        np.array_equal(small_epsilon.model.weights_q16, large_epsilon.model.weights_q16)
        and np.array_equal(small_epsilon.model.bias_q16, large_epsilon.model.bias_q16)
    )


def test_fit_kmeans_contexts_use_deterministic_settings_and_round_centers_passes(
    mocker: MockerFixture,
) -> None:
    captured: dict[str, object] = {}
    raw_centers = np.array(
        [
            [0.5] * len(feature_names(0)),
            [-0.5] * len(feature_names(0)),
            [1.6] * len(feature_names(0)),
            [-1.6] * len(feature_names(0)),
        ],
        dtype=np.float64,
    )

    class _FakeKMeans:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def fit(self, data: np.ndarray) -> None:
            captured["data_dtype"] = data.dtype
            captured["n_samples"] = int(data.shape[0])
            self.cluster_centers_ = raw_centers

    mocker.patch.object(training_linear, "KMeans", _FakeKMeans)
    image = build_image(height=4, width=5, seed=DEFAULT_SEED)
    features, targets = build_linear_training_samples(image, "G")

    fit = fit_linear_channel(
        features,
        targets,
        channel="G",
        config=_config(context_mode=CONTEXT_KMEANS, context_count=4, alpha=0.1),
    )

    assert captured["n_clusters"] == 4
    assert captured["init"] == "k-means++"
    assert captured["n_init"] == 1
    assert captured["max_iter"] == KMEANS_MAX_ITER == 100
    assert captured["random_state"] == TRAINING_SEED == 42
    assert captured["algorithm"] == "lloyd"
    assert captured["data_dtype"] == np.dtype(np.float64)
    assert captured["n_samples"] == int(features.shape[0])
    assert fit.model.centers is not None
    assert fit.model.centers.dtype == np.int64
    expected = np.array(
        [
            [1] * len(feature_names(0)),
            [-1] * len(feature_names(0)),
            [2] * len(feature_names(0)),
            [-2] * len(feature_names(0)),
        ],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(fit.model.centers, expected)


def test_fit_linear_channel_validation_rejects_malformed_inputs_fails() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    features, targets = build_linear_training_samples(image, "G")
    config = _config()
    with pytest.raises(ValueError, match="Unsupported channel"):
        fit_linear_channel(features, targets, channel="X", config=config)
    with pytest.raises(TypeError, match=r"features must be a numpy\.ndarray"):
        fit_linear_channel(cast(np.ndarray, features.tolist()), targets, channel="G", config=config)
    with pytest.raises(ValueError, match="features must be 2-D"):
        fit_linear_channel(features.reshape(-1), targets, channel="G", config=config)
    with pytest.raises(TypeError, match="integer dtype"):
        fit_linear_channel(
            features.astype(np.float64),
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="at least one sample"):
        fit_linear_channel(
            np.zeros((0, features.shape[1]), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="Feature matrix has"):
        fit_linear_channel(features[:, :-1], targets, channel="G", config=config)
    with pytest.raises(ValueError, match="Feature matrix has"):
        fit_linear_channel(features, targets, channel="R", config=config)
    with pytest.raises(TypeError, match=r"targets must be a numpy\.ndarray"):
        fit_linear_channel(
            features,
            cast(np.ndarray, targets.tolist()),
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="targets must be 1-D"):
        fit_linear_channel(
            features,
            targets.reshape(-1, 1),
            channel="G",
            config=config,
        )
    with pytest.raises(TypeError, match="integer dtype"):
        fit_linear_channel(
            features,
            targets.astype(np.float64),
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="Target count"):
        fit_linear_channel(features, targets[:-1], channel="G", config=config)


def test_zero_target_fit_reproduces_med_predictions_for_all_channels_passes() -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    loco = LocoIPredictor()
    models: dict[str, LinearChannelModel] = {}
    for channel in CHANNEL_ORDER:
        features, _targets = build_linear_training_samples(image, channel)
        zeros = np.zeros(features.shape[0], dtype=np.int64)
        fit = fit_linear_channel(
            features,
            zeros,
            channel=channel,
            config=_config(context_mode=CONTEXT_QUANTIZED_GRADIENTS, loss=LOSS_L2_RIDGE),
        )
        models[channel] = fit.model
    predictor = LinearPredictor((models["G"], models["R"], models["B"]))

    for channel_index in range(len(CHANNEL_ORDER)):
        np.testing.assert_array_equal(
            predictor.predict_channel(image, channel_index),
            loco.predict_channel(image, channel_index),
        )
        for cursor in iter_channel_traversal(3, 4, channel_index):
            assert predictor.predict(image, cursor) == loco.predict(image, cursor)


def test_save_linear_bundle_writes_validated_joblib_metadata_and_rejects_bad_mappings_passes(
    tmp_path: Path,
) -> None:
    models = build_linear_channel_models(
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=4,
        seed=DEFAULT_SEED,
    )
    provenance = LinearBundleProvenance(
        dataset_files=("01.png", "02.png"),
        seed=42,
        split={"rule": "per_image_pixels", "train_fraction": 0.9},
        tuning={"selected_hyperparameters": _config().as_metadata()},
        architecture={"type": "linear"},
    )

    metadata = save_linear_bundle(
        tmp_path / "models",
        models,
        version="v2",
        provenance=provenance,
    )

    bundle_dir = tmp_path / "models" / "linear" / "v2"
    assert metadata.version == "v2"
    assert metadata.predictor.value == "linear"
    assert metadata.dataset_files == ["01.png", "02.png"]
    assert metadata.seed == 42
    assert metadata.split == {"rule": "per_image_pixels", "train_fraction": 0.9}
    assert metadata.tuning == {"selected_hyperparameters": _config().as_metadata()}
    assert metadata.quantization == linear_quantization_metadata()
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["type"] == "linear"
    assert set(cast(dict[str, object], metadata.architecture["channels"])) == set(CHANNEL_ORDER)
    assert validate_bundle(bundle_dir) == metadata
    loaded = load_bundle(bundle_dir)
    for channel in CHANNEL_ORDER:
        artifact = cast(
            LinearChannelModel,
            load_channel_artifact(bundle_dir, channel, "linear"),
        )
        assert isinstance(artifact, LinearChannelModel)
        np.testing.assert_array_equal(artifact.weights_q16, models[channel].weights_q16)
        np.testing.assert_array_equal(artifact.bias_q16, models[channel].bias_q16)
        loaded_artifact = cast(LinearChannelModel, loaded.channel(channel))
        np.testing.assert_array_equal(loaded_artifact.weights_q16, models[channel].weights_q16)

    with pytest.raises(ValueError, match="exactly channels G, R and B"):
        save_linear_bundle(
            tmp_path / "bad-missing",
            {"G": models["G"], "R": models["R"]},
        )
    with pytest.raises(ValueError, match="exactly channels G, R and B"):
        save_linear_bundle(
            tmp_path / "bad-extra",
            {**models, "X": models["G"]},
        )
    with pytest.raises(TypeError, match="must be a LinearChannelModel"):
        save_linear_bundle(
            tmp_path / "bad-type",
            cast(dict[str, LinearChannelModel], {**models, "B": object()}),
        )
    with pytest.raises(
        ValueError,
        match="Channel 'R' mapping contains a model for channel 'G'",
    ):
        save_linear_bundle(
            tmp_path / "bad-channel",
            {"G": models["G"], "R": models["G"], "B": models["B"]},
        )


def test_save_linear_bundle_default_version_and_provenance_passes(tmp_path: Path) -> None:
    models = build_linear_channel_models()
    metadata = save_linear_bundle(tmp_path / "models", models)

    assert metadata.version == DEFAULT_VERSION == "v1"
    assert metadata.dataset_files == []
    assert metadata.seed == TRAINING_SEED
    assert metadata.split == {}
    assert metadata.tuning == {}
    assert metadata.architecture["type"] == "linear"
    assert (tmp_path / "models" / "linear" / "v1" / "metadata.json").is_file()
