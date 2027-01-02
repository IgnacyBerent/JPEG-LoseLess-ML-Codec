from typing import cast

import pytest

from jpg_compress.training.dataset import DatasetImage
from jpg_compress.training.linear import LOSS_L2_RIDGE, LinearConfig
from jpg_compress.training.metrics import (
    ChannelValidationMetrics,
    GridConfigResult,
    ValidationMetrics,
)
from jpg_compress.training.pipeline import (
    PRIMARY_METRIC_ID,
    TIE_BREAKER_ORDER,
    build_grid_results_metadata,
    build_sampling_metadata,
    build_split_metadata,
    build_tuning_metadata,
)
from jpg_compress.training.split import (
    SPLIT_RNG_DESCRIPTION,
    SPLIT_RULE_DESCRIPTION,
    SPLIT_TRAIN_FRACTION,
    SPLIT_VALIDATION_FRACTION,
    split_pixel_indices,
)
from tests.factories import CHANNEL_ORDER, DEFAULT_SEED, build_image


def _validation_metrics(entropy: float, mae: float) -> ValidationMetrics:
    return ValidationMetrics.from_channels(
        {
            channel: ChannelValidationMetrics(
                channel=channel,
                entropy=entropy,
                mae=mae,
                sample_count=12,
            )
            for channel in CHANNEL_ORDER
        }
    )


def test_build_split_metadata_records_rule_seed_sampling_and_per_image_counts_passes() -> None:
    first = build_image(height=3, width=4, seed=DEFAULT_SEED)
    second = build_image(height=4, width=5, seed=DEFAULT_SEED + 1)
    images = (
        DatasetImage(filename="01.png", image=first),
        DatasetImage(filename="02.png", image=second),
    )
    splits = (
        split_pixel_indices(12, image_index=0, seed=42),
        split_pixel_indices(20, image_index=1, seed=42),
    )

    metadata = build_split_metadata(
        images,
        splits,
        seed=42,
        sampling={"rule": "uniform", "seed": 42},
    )

    assert metadata == {
        "rule": SPLIT_RULE_DESCRIPTION,
        "train_fraction": SPLIT_TRAIN_FRACTION,
        "validation_fraction": SPLIT_VALIDATION_FRACTION,
        "validation_count_formula": "max(1, int(0.10 * height * width))",
        "rng": SPLIT_RNG_DESCRIPTION,
        "image_order": "sorted dataset filename order",
        "seed": 42,
        "images": [
            {
                "filename": "01.png",
                "width": 4,
                "height": 3,
                "pixels": 12,
                "train_pixels": 11,
                "validation_pixels": 1,
            },
            {
                "filename": "02.png",
                "width": 5,
                "height": 4,
                "pixels": 20,
                "train_pixels": 18,
                "validation_pixels": 2,
            },
        ],
        "sampling": {"rule": "uniform", "seed": 42},
    }
    with pytest.raises(ValueError, match="does not match split count"):
        build_split_metadata(images, splits[:1], seed=42, sampling={})


def test_build_sampling_metadata_emits_canonical_g_r_b_count_mappings_passes() -> None:
    metadata = build_sampling_metadata(
        rule="sample",
        rng_description="rng",
        seed=42,
        max_pixels_per_channel=50,
        available_pixels_per_channel={"B": 30, "G": 10, "R": 20},
        sampled_pixels_per_channel={"B": 7, "G": 1, "R": 2},
    )

    assert metadata == {
        "rule": "sample",
        "rng": "rng",
        "seed": 42,
        "max_pixels_per_channel": 50,
        "available_pixels_per_channel": {"G": 10, "R": 20, "B": 30},
        "sampled_pixels_per_channel": {"G": 1, "R": 2, "B": 7},
    }
    available_counts = cast(dict[str, int], metadata["available_pixels_per_channel"])
    sampled_counts = cast(dict[str, int], metadata["sampled_pixels_per_channel"])
    assert tuple(available_counts) == CHANNEL_ORDER
    assert tuple(sampled_counts) == CHANNEL_ORDER


def test_build_grid_and_tuning_metadata_record_full_grid_selection_and_sampling_passes() -> None:
    first_config = LinearConfig(
        context_mode="quantized_gradients",
        context_count=4,
        alpha=0.1,
        loss=LOSS_L2_RIDGE,
        seed=42,
    )
    second_config = LinearConfig(
        context_mode="kmeans",
        context_count=8,
        alpha=1.0,
        loss=LOSS_L2_RIDGE,
        seed=42,
    )
    first_metrics = _validation_metrics(1.25, 2.5)
    second_metrics = _validation_metrics(0.75, 1.75)
    results = (
        GridConfigResult(
            config=first_config,
            validation_metrics=first_metrics,
            artifact_size_bytes=100,
            inference_cost=3.0,
        ),
        GridConfigResult(
            config=second_config,
            validation_metrics=second_metrics,
            artifact_size_bytes=200,
            inference_cost=4.5,
        ),
    )

    def metadata_for(config: LinearConfig) -> dict[str, object]:
        return config.as_metadata()

    grid_metadata = build_grid_results_metadata(results, config_metadata=metadata_for)

    assert PRIMARY_METRIC_ID == "conditional_residual_entropy_bits_per_subpixel"
    assert TIE_BREAKER_ORDER == (
        "validation_mean_absolute_error",
        "artifact_size_bytes",
        "inference_cost",
        "lexicographic_configuration",
    )
    assert len(grid_metadata) == 2
    assert grid_metadata[0] == {
        "configuration": first_config.as_metadata(),
        "validation_entropy": first_metrics.entropy,
        "validation_mae": first_metrics.mae,
        "validation_metrics": first_metrics.as_metadata(),
        "artifact_size_bytes": 100,
        "inference_cost": 3.0,
    }
    assert grid_metadata[1] == {
        "configuration": second_config.as_metadata(),
        "validation_entropy": second_metrics.entropy,
        "validation_mae": second_metrics.mae,
        "validation_metrics": second_metrics.as_metadata(),
        "artifact_size_bytes": 200,
        "inference_cost": 4.5,
    }

    tuning = build_tuning_metadata(
        method="linear",
        selected=results[1],
        results=results,
        config_metadata=metadata_for,
        sampling={"rule": "sample"},
    )

    assert tuning == {
        "method": "linear",
        "primary_metric": PRIMARY_METRIC_ID,
        "tie_breakers": list(TIE_BREAKER_ORDER),
        "grid_size": 2,
        "selected_configuration": second_config.as_metadata(),
        "validation_metrics": second_metrics.as_metadata(),
        "grid_results": grid_metadata,
        "sampling": {"rule": "sample"},
    }
