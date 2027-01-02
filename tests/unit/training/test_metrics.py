import math
from typing import cast

import numpy as np
import pytest

from jpg_compress.entropy.context import compute_context_plane
from jpg_compress.training.metrics import (
    ChannelValidationMetrics,
    GridConfigResult,
    ValidationMetrics,
    conditional_residual_entropy,
    evaluate_channel_predictions,
    mean_absolute_error,
    select_best_grid_result,
)
from tests.factories import CHANNEL_ORDER, DEFAULT_SEED, build_image


def _channel_metrics(
    channel: str,
    entropy: float,
    mae: float,
    *,
    sample_count: int = 10,
) -> ChannelValidationMetrics:
    return ChannelValidationMetrics(
        channel=channel,
        entropy=entropy,
        mae=mae,
        sample_count=sample_count,
    )


def _validation_metrics(*, entropy: float = 1.0, mae: float = 1.0) -> ValidationMetrics:
    return ValidationMetrics.from_channels(
        {channel: _channel_metrics(channel, entropy, mae) for channel in CHANNEL_ORDER}
    )


def _grid_result(
    config: str,
    *,
    entropy: float = 1.0,
    mae: float = 1.0,
    size: int = 100,
    cost: float = 1.0,
) -> GridConfigResult[str]:
    return GridConfigResult(
        config=config,
        validation_metrics=_validation_metrics(entropy=entropy, mae=mae),
        artifact_size_bytes=size,
        inference_cost=cost,
    )


@pytest.mark.parametrize(
    ("residuals", "contexts", "expected"),
    [
        ([0, 0, 1, 1], [0, 0, 0, 0], 1.0),
        ([0, 1, 2, 3], [0, 0, 0, 0], 2.0),
        ([0, 1, 2, 3], [0, 0, 1, 1], 1.0),
        ([0, 0, 0, 1], [0, 0, 0, 0], -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))),
        ([0, 1, 2], [0, 0, 1], 2.0 / 3.0),
        ([-2, -2, 2, 2], [0, 0, 0, 0], 1.0),
        ([7], [13], 0.0),
    ],
    ids=[
        "uniform-binary",
        "uniform-four-symbols",
        "per-context-uniform",
        "binary-skew",
        "deterministic-context-ignored",
        "negative-residuals",
        "single-sample",
    ],
)
def test_conditional_residual_entropy_matches_hand_calculated_values_passes(
    residuals: list[int],
    contexts: list[int],
    expected: float,
) -> None:
    value = conditional_residual_entropy(
        np.asarray(residuals, dtype=np.int64),
        np.asarray(contexts, dtype=np.int64),
    )

    assert isinstance(value, float)
    assert math.isfinite(value)
    assert value == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("residuals", "contexts", "error", "fragment"),
    [
        ([[0, 1]], [[0, 0]], ValueError, "residuals must be 1-D"),
        (np.asarray([0.0]), np.asarray([0]), TypeError, "integer dtype"),
        (np.asarray([0, 1]), np.asarray([0]), ValueError, "does not match contexts shape"),
        (
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.int64),
            ValueError,
            "at least one",
        ),
        (np.asarray([0]), np.asarray([-1]), ValueError, "non-negative"),
    ],
    ids=["two-dimensional", "float-dtype", "shape-mismatch", "empty", "negative-context"],
)
def test_conditional_residual_entropy_rejects_invalid_inputs_fails(
    residuals: object,
    contexts: object,
    error: type[Exception],
    fragment: str,
) -> None:
    residual_array = (
        residuals if isinstance(residuals, np.ndarray) else np.asarray(residuals, dtype=np.int64)
    )
    context_array = (
        contexts if isinstance(contexts, np.ndarray) else np.asarray(contexts, dtype=np.int64)
    )

    with pytest.raises(error, match=fragment):
        conditional_residual_entropy(residual_array, context_array)


@pytest.mark.parametrize("channel", range(3), ids=["g", "r", "b"])
def test_evaluate_channel_predictions_uses_shared_contexts_and_integer_residuals_passes(
    channel: int,
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED)
    actual = np.asarray(image[..., channel], dtype=np.int64)
    predictions = np.clip(actual - 3, 0, 255).astype(np.int64)
    validation_indices = np.arange(1, 20, 2, dtype=np.int64)
    expected_actual = actual.reshape(-1)[validation_indices]
    expected_predictions = predictions.reshape(-1)[validation_indices]
    expected_residuals = expected_actual - expected_predictions
    expected_contexts = np.asarray(
        compute_context_plane(image, channel, bit_depth=8), dtype=np.int64
    ).reshape(-1)[validation_indices]

    metrics = evaluate_channel_predictions(
        image,
        channel,
        predictions,
        validation_indices,
        bit_depth=8,
    )

    assert len(np.unique(expected_contexts)) > 1
    assert metrics.channel == CHANNEL_ORDER[channel]
    assert metrics.sample_count == int(validation_indices.size)
    assert metrics.entropy == pytest.approx(
        conditional_residual_entropy(expected_residuals, expected_contexts),
        abs=1e-12,
    )
    assert metrics.mae == pytest.approx(mean_absolute_error(expected_residuals), abs=1e-12)


def test_evaluate_channel_predictions_rejects_non_integer_and_malformed_predictions_fails() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    indices = np.asarray([0, 1], dtype=np.int64)

    with pytest.raises(TypeError, match="integer dtype"):
        evaluate_channel_predictions(
            image,
            0,
            cast(np.ndarray, np.zeros((2, 3), dtype=np.float64)),
            indices,
        )
    with pytest.raises(ValueError, match="does not match image plane"):
        evaluate_channel_predictions(
            image,
            0,
            np.zeros((3, 2), dtype=np.int64),
            indices,
        )
    with pytest.raises(ValueError, match="channel must be 0, 1 or 2"):
        evaluate_channel_predictions(
            image,
            3,
            np.zeros((2, 3), dtype=np.int64),
            indices,
        )
    with pytest.raises(ValueError, match="outside the image pixel range"):
        evaluate_channel_predictions(
            image,
            0,
            np.zeros((2, 3), dtype=np.int64),
            np.asarray([0, 6], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_channel_predictions(
            image,
            0,
            np.zeros((2, 3), dtype=np.int64),
            np.asarray([], dtype=np.int64),
        )


def test_validation_metrics_averages_g_r_b_channels_and_emits_deterministic_metadata_passes() -> (
    None
):
    channels = {
        "B": _channel_metrics("B", 6.0, 8.0, sample_count=30),
        "G": _channel_metrics("G", 1.0, 2.0, sample_count=10),
        "R": _channel_metrics("R", 2.0, 5.0, sample_count=20),
    }

    metrics = ValidationMetrics.from_channels(channels)

    assert tuple(metrics.channels) == CHANNEL_ORDER
    assert metrics.entropy == pytest.approx(3.0, abs=1e-12)
    assert metrics.mae == pytest.approx(5.0, abs=1e-12)
    assert metrics.sample_count == 60
    assert metrics.as_metadata() == {
        "primary_metric": "conditional_residual_entropy_bits_per_subpixel",
        "entropy": 3.0,
        "mae": 5.0,
        "validation_subpixels": 60,
        "channels": {
            "G": {
                "channel": "G",
                "entropy_bits_per_subpixel": 1.0,
                "mean_absolute_error": 2.0,
                "validation_pixels": 10,
            },
            "R": {
                "channel": "R",
                "entropy_bits_per_subpixel": 2.0,
                "mean_absolute_error": 5.0,
                "validation_pixels": 20,
            },
            "B": {
                "channel": "B",
                "entropy_bits_per_subpixel": 6.0,
                "mean_absolute_error": 8.0,
                "validation_pixels": 30,
            },
        },
    }

    with pytest.raises(ValueError, match="exactly channels G, R and B"):
        ValidationMetrics.from_channels({"G": channels["G"], "R": channels["R"]})
    with pytest.raises(ValueError, match="exactly channels G, R and B"):
        ValidationMetrics.from_channels({**channels, "X": channels["G"]})


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        (
            [
                _grid_result("a", entropy=1.0, mae=0.0, size=1, cost=0.0),
                _grid_result("b", entropy=0.9, mae=99.0, size=999, cost=999.0),
            ],
            "b",
        ),
        (
            [
                _grid_result("a", entropy=1.0, mae=1.0, size=100, cost=1.0),
                _grid_result("b", entropy=1.0, mae=0.5, size=999, cost=999.0),
            ],
            "b",
        ),
        (
            [
                _grid_result("a", entropy=1.0, mae=1.0, size=100, cost=1.0),
                _grid_result("b", entropy=1.0, mae=1.0, size=50, cost=999.0),
            ],
            "b",
        ),
        (
            [
                _grid_result("a", entropy=1.0, mae=1.0, size=100, cost=2.0),
                _grid_result("b", entropy=1.0, mae=1.0, size=100, cost=1.0),
            ],
            "b",
        ),
    ],
    ids=["entropy", "mae", "artifact-size", "inference-cost"],
)
def test_select_best_grid_result_applies_tie_breakers_in_order_passes(
    results: list[GridConfigResult[str]],
    expected: str,
) -> None:
    selected = select_best_grid_result(results)

    assert selected.config == expected


def test_select_best_grid_result_final_tie_uses_deterministic_config_key_passes() -> None:
    first = _grid_result("b")
    second = _grid_result("a")

    explicit = select_best_grid_result([first, second], config_key=lambda config: (config,))
    explicit_reversed = select_best_grid_result(
        [second, first], config_key=lambda config: (config,)
    )

    class _NamedConfig:
        def __init__(self, name: str) -> None:
            self.name = name

        def as_metadata(self) -> dict[str, object]:
            return {"name": self.name}

    metadata_a = _grid_result(cast(str, _NamedConfig("a")))
    metadata_b = _grid_result(cast(str, _NamedConfig("b")))
    default_order = select_best_grid_result([metadata_b, metadata_a])
    default_reversed = select_best_grid_result([metadata_a, metadata_b])

    assert explicit.config == explicit_reversed.config == "a"
    assert cast(_NamedConfig, default_order.config).name == "a"
    assert cast(_NamedConfig, default_reversed.config).name == "a"


def test_select_best_grid_result_rejects_empty_grid_fails() -> None:
    with pytest.raises(ValueError, match="at least one configuration result"):
        select_best_grid_result([])
