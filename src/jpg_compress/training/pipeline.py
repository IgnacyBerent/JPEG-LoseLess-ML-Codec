"""Shared deterministic pipeline metadata builders for training methods.

Implements the reusable dataset/split/sampling/grid provenance records of
C-ADR-0005 and C-ADR-0006 and the training-only orchestration boundary of
C-ADR-0004, E-ADR-0004, P-ADR-0001, P-ADR-0002, P-ADR-0005 and P-ADR-0006 so
linear and later GBDT/CNN pipelines write identical metadata structures. This
module is never imported by deployed inference paths.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Final

from jpg_compress.training.dataset import DatasetImage
from jpg_compress.training.metrics import GridConfigResult
from jpg_compress.training.split import (
    SPLIT_RNG_DESCRIPTION,
    SPLIT_RULE_DESCRIPTION,
    SPLIT_TRAIN_FRACTION,
    SPLIT_VALIDATION_FRACTION,
    ImagePixelSplit,
)

PRIMARY_METRIC_ID: Final = "conditional_residual_entropy_bits_per_subpixel"
TIE_BREAKER_ORDER: Final[tuple[str, ...]] = (
    "validation_mean_absolute_error",
    "artifact_size_bytes",
    "inference_cost",
    "lexicographic_configuration",
)


def build_split_metadata(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    *,
    seed: int,
    sampling: Mapping[str, object],
) -> dict[str, object]:
    """Build deterministic split and sampling provenance for metadata.json."""
    if len(images) != len(splits):
        raise ValueError(f"Image count {len(images)} does not match split count {len(splits)}.")
    image_entries: list[dict[str, object]] = []
    for image, split in zip(images, splits, strict=True):
        height, width = int(image.image.shape[0]), int(image.image.shape[1])
        image_entries.append(
            {
                "filename": image.filename,
                "width": width,
                "height": height,
                "pixels": int(split.pixel_count),
                "train_pixels": split.train_count,
                "validation_pixels": split.validation_count,
            }
        )
    return {
        "rule": SPLIT_RULE_DESCRIPTION,
        "train_fraction": SPLIT_TRAIN_FRACTION,
        "validation_fraction": SPLIT_VALIDATION_FRACTION,
        "validation_count_formula": "max(1, int(0.10 * height * width))",
        "rng": SPLIT_RNG_DESCRIPTION,
        "image_order": "sorted dataset filename order",
        "seed": seed,
        "images": image_entries,
        "sampling": dict(sampling),
    }


def build_sampling_metadata(
    *,
    rule: str,
    rng_description: str,
    seed: int,
    max_pixels_per_channel: int,
    available_pixels_per_channel: Mapping[str, int],
    sampled_pixels_per_channel: Mapping[str, int],
) -> dict[str, object]:
    """Build deterministic sampling-rule provenance for one pipeline stage."""
    return {
        "rule": rule,
        "rng": rng_description,
        "seed": seed,
        "max_pixels_per_channel": max_pixels_per_channel,
        "available_pixels_per_channel": {
            channel: int(available_pixels_per_channel[channel]) for channel in ("G", "R", "B")
        },
        "sampled_pixels_per_channel": {
            channel: int(sampled_pixels_per_channel[channel]) for channel in ("G", "R", "B")
        },
    }


def build_grid_results_metadata[ConfigT](
    results: Sequence[GridConfigResult[ConfigT]],
    *,
    config_metadata: Callable[[ConfigT], Mapping[str, object]],
) -> list[dict[str, object]]:
    """Build deterministic metadata records for every evaluated grid config."""
    return [
        {
            "configuration": dict(config_metadata(result.config)),
            "validation_entropy": result.validation_metrics.entropy,
            "validation_mae": result.validation_metrics.mae,
            "validation_metrics": result.validation_metrics.as_metadata(),
            "artifact_size_bytes": int(result.artifact_size_bytes),
            "inference_cost": float(result.inference_cost),
        }
        for result in results
    ]


def build_tuning_metadata[ConfigT](
    *,
    method: str,
    selected: GridConfigResult[ConfigT],
    results: Sequence[GridConfigResult[ConfigT]],
    config_metadata: Callable[[ConfigT], Mapping[str, object]],
    sampling: Mapping[str, object],
) -> dict[str, object]:
    """Build deterministic selected-config and full-grid tuning provenance."""
    return {
        "method": method,
        "primary_metric": PRIMARY_METRIC_ID,
        "tie_breakers": list(TIE_BREAKER_ORDER),
        "grid_size": len(results),
        "selected_configuration": dict(config_metadata(selected.config)),
        "validation_metrics": selected.validation_metrics.as_metadata(),
        "grid_results": build_grid_results_metadata(results, config_metadata=config_metadata),
        "sampling": dict(sampling),
    }


__all__ = [
    "PRIMARY_METRIC_ID",
    "TIE_BREAKER_ORDER",
    "build_grid_results_metadata",
    "build_sampling_metadata",
    "build_split_metadata",
    "build_tuning_metadata",
]
