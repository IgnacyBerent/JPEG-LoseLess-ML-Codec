"""Linear grid selection, validation evaluation and refit orchestration.

Implements the exhaustive 80-configuration linear/ridge grid selection,
deployment-path validation conditional residual entropy/MAE metrics,
deterministic all-pixel refit, Q16.16 quantization and per-channel bundle
metadata provenance of C-ADR-0004, C-ADR-0005, C-ADR-0006, E-ADR-0004,
P-ADR-0001, P-ADR-0002, P-ADR-0005 and P-ADR-0006. This training-only module is
never imported by deployed predictor, entropy, codec or format paths.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np

from jpg_compress.contracts import ModelBundleMetadataSchema
from jpg_compress.entropy.context import compute_context_plane
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    bundle_directory,
    validate_bundle,
)
from jpg_compress.predictors.features import (
    extract_feature_plane,
    extract_target_plane,
    feature_names,
)
from jpg_compress.predictors.linear import (
    CONTEXT_KMEANS,
    LinearChannelModel,
    _predict_plane,
)
from jpg_compress.predictors.registry import LINEAR_ID
from jpg_compress.training.dataset import DatasetImage, load_kodak_dataset
from jpg_compress.training.linear import (
    TRAINING_SEED,
    LinearBundleProvenance,
    LinearConfig,
    enumerate_linear_configs,
    fit_linear_channel,
    save_linear_bundle,
)
from jpg_compress.training.metrics import (
    ChannelValidationMetrics,
    ConfigSortKey,
    GridConfigResult,
    ValidationMetrics,
    conditional_residual_entropy,
    mean_absolute_error,
    select_best_grid_result,
)
from jpg_compress.training.pipeline import (
    build_sampling_metadata,
    build_split_metadata,
    build_tuning_metadata,
)
from jpg_compress.training.split import (
    LINEAR_REFIT_RNG_DESCRIPTION,
    LINEAR_REFIT_SAMPLING_RULE,
    LINEAR_TUNING_RNG_DESCRIPTION,
    LINEAR_TUNING_SAMPLING_RULE,
    MAX_LINEAR_TRAIN_PIXELS,
    ImagePixelSplit,
    build_dataset_splits,
    linear_sample_stream,
    sample_uniform_indices,
)
from jpg_compress.utils.pixels import CHANNEL_ORDER, DEFAULT_BIT_DEPTH

ProgressCallback = Callable[[str], None]

_QUANTIZED_GRADIENT_WORK: Final = 3.0


@dataclass(frozen=True, slots=True)
class ChannelTuningData:
    """Sampled training and complete validation arrays for one channel."""

    train_features: np.ndarray
    train_targets: np.ndarray
    validation_features: np.ndarray
    validation_actual: np.ndarray
    validation_contexts: np.ndarray


@dataclass(frozen=True, slots=True)
class LinearTrainingResult:
    """Outcome of one deterministic linear selection/refit training run."""

    selected_config: LinearConfig
    validation_metrics: ValidationMetrics
    grid_results: tuple[GridConfigResult[LinearConfig], ...]
    metadata: ModelBundleMetadataSchema
    bundle_dir: Path
    models: MappingProxyType[str, LinearChannelModel]


def linear_config_sort_key(config: LinearConfig) -> ConfigSortKey:
    """Return the documented lexicographic final tie-break key for a config.

    The key order is ``(context_mode, context_count, alpha, loss)``; lower
    lexicographic config wins only after entropy, MAE, artifact size and
    deterministic inference cost are all tied.
    """
    return (config.context_mode, config.context_count, config.alpha, config.loss)


def linear_model_artifact_size_bytes(model: LinearChannelModel) -> int:
    """Return deterministic quantized artifact storage bytes for one channel."""
    size = int(model.weights_q16.nbytes) + int(model.bias_q16.nbytes)
    if model.centers is not None:
        size += int(model.centers.nbytes)
    return size


def linear_inference_cost(model: LinearChannelModel) -> float:
    """Return a deterministic lower-is-faster per-subpixel inference cost estimate.

    Quantized-gradient context assignment performs three gradient comparisons,
    while K-means context assignment compares every feature against every
    center; both add one feature-length dot product.
    """
    feature_count = int(model.weights_q16.shape[1])
    if model.context_mode == CONTEXT_KMEANS:
        context_work = float(model.context_count * feature_count)
    else:
        context_work = _QUANTIZED_GRADIENT_WORK
    return context_work + float(feature_count)


def run_linear_training(
    *,
    dataset_dir: Path = Path("dataset"),
    models_root: Path = Path("models"),
    version: str = DEFAULT_VERSION,
    seed: int = TRAINING_SEED,
    configs: Sequence[LinearConfig] | None = None,
    progress: ProgressCallback | None = None,
) -> LinearTrainingResult:
    """Run deterministic linear training, selection, refit and bundle export.

    Args:
        dataset_dir: Directory containing exactly the 24 Kodak PNG images.
        models_root: Root directory for ``linear/<version>/`` artifacts.
        version: Safe bundle version path component, default ``v1``.
        seed: Deterministic protocol seed; default and fixed protocol seed is
            ``42``.
        configs: Optional explicit configs for tiny synthetic tests; defaults
            to all 80 exhaustive grid configurations.
        progress: Optional callback receiving human-readable progress lines.

    Returns:
        Selected configuration, validation metrics, full grid results, written
        metadata and validated bundle directory.

    Raises:
        TypeError: If options have invalid types.
        ValueError: If the dataset, configs or artifact metadata are invalid.
    """
    _validate_path(models_root, "models_root")
    bundle_directory(models_root, LINEAR_ID, version)
    config_list = _resolve_configs(configs, seed=seed)
    _emit(progress, f"Loading Kodak dataset from {dataset_dir}...")
    images = load_kodak_dataset(dataset_dir)
    _emit(progress, f"Loaded {len(images)} sorted dataset images.")
    splits = build_dataset_splits(
        [int(image.image.shape[0]) * int(image.image.shape[1]) for image in images],
        seed=seed,
    )
    _emit(progress, f"Built deterministic 90/10 per-image splits with seed {seed}.")

    channel_results = _evaluate_grid_channels(
        images,
        splits,
        config_list,
        seed=seed,
        progress=progress,
    )
    grid_results = _assemble_grid_results(config_list, channel_results)
    selected = select_best_grid_result(
        grid_results,
        config_key=linear_config_sort_key,
    )
    _emit(
        progress,
        "Selected linear configuration "
        f"{selected.config.as_metadata()} with validation entropy "
        f"{selected.validation_metrics.entropy:.6f} bits/subpixel and MAE "
        f"{selected.validation_metrics.mae:.6f}.",
    )

    final_models = _refit_final_models(
        images,
        selected.config,
        seed=seed,
        progress=progress,
    )
    provenance, sampling_metadata = _build_provenance(
        images,
        splits,
        selected,
        grid_results,
        seed=seed,
    )
    _emit(progress, f"Writing linear bundle to {models_root / LINEAR_ID / version}...")
    save_linear_bundle(
        models_root,
        final_models,
        version=version,
        provenance=provenance,
    )
    bundle_dir = bundle_directory(models_root, LINEAR_ID, version)
    metadata = validate_bundle(
        bundle_dir,
        expected_method=LINEAR_ID,
        expected_version=version,
    )
    _emit(
        progress,
        f"Validated bundle {bundle_dir} (bundle hash {metadata.bundle_hash}, "
        f"sampling stages: {', '.join(sampling_metadata)}).",
    )
    return LinearTrainingResult(
        selected_config=selected.config,
        validation_metrics=selected.validation_metrics,
        grid_results=tuple(grid_results),
        metadata=metadata,
        bundle_dir=bundle_dir,
        models=MappingProxyType(final_models),
    )


def _resolve_configs(
    configs: Sequence[LinearConfig] | None,
    *,
    seed: int,
) -> tuple[LinearConfig, ...]:
    if configs is None:
        return enumerate_linear_configs(seed=seed)
    if not isinstance(configs, Sequence) or isinstance(configs, (str, bytes)):
        raise TypeError("configs must be a sequence of LinearConfig values or None.")
    resolved = tuple(configs)
    if len(resolved) == 0:
        raise ValueError("Linear training requires at least one grid configuration.")
    for config in resolved:
        if not isinstance(config, LinearConfig):
            raise TypeError(
                f"Grid configs must be LinearConfig instances; got {type(config).__name__}."
            )
    return resolved


def _evaluate_grid_channels(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    configs: Sequence[LinearConfig],
    *,
    seed: int,
    progress: ProgressCallback | None,
) -> dict[str, list[tuple[ChannelValidationMetrics, int, float]]]:
    results: dict[str, list[tuple[ChannelValidationMetrics, int, float]]] = {}
    for channel_index, channel_name in enumerate(CHANNEL_ORDER):
        _emit(
            progress,
            f"Preparing training/validation features for channel {channel_name}...",
        )
        data = _prepare_channel_tuning_data(
            images,
            splits,
            channel_index,
            seed=seed,
        )
        channel_entries: list[tuple[ChannelValidationMetrics, int, float]] = []
        for config_index, config in enumerate(configs):
            _emit(
                progress,
                f"Channel {channel_name}: evaluating config {config_index + 1}/{len(configs)}.",
            )
            fit = fit_linear_channel(
                data.train_features,
                data.train_targets,
                channel=channel_name,
                config=config,
            )
            predictions = _predict_from_features(fit.model, data.validation_features)
            residuals = data.validation_actual - predictions
            metrics = ChannelValidationMetrics(
                channel=channel_name,
                entropy=conditional_residual_entropy(residuals, data.validation_contexts),
                mae=mean_absolute_error(residuals),
                sample_count=int(residuals.size),
            )
            channel_entries.append(
                (
                    metrics,
                    linear_model_artifact_size_bytes(fit.model),
                    linear_inference_cost(fit.model),
                )
            )
        results[channel_name] = channel_entries
        _emit(progress, f"Finished validating channel {channel_name}.")
    return results


def _assemble_grid_results(
    configs: Sequence[LinearConfig],
    channel_results: Mapping[str, list[tuple[ChannelValidationMetrics, int, float]]],
) -> list[GridConfigResult[LinearConfig]]:
    results: list[GridConfigResult[LinearConfig]] = []
    for config_index, config in enumerate(configs):
        channels = {
            channel_name: channel_results[channel_name][config_index][0]
            for channel_name in CHANNEL_ORDER
        }
        metrics = ValidationMetrics.from_channels(channels)
        artifact_size = sum(
            channel_results[channel_name][config_index][1] for channel_name in CHANNEL_ORDER
        )
        inference_cost = sum(
            channel_results[channel_name][config_index][2] for channel_name in CHANNEL_ORDER
        )
        results.append(
            GridConfigResult(
                config=config,
                validation_metrics=metrics,
                artifact_size_bytes=int(artifact_size),
                inference_cost=float(inference_cost),
            )
        )
    return results


def _prepare_channel_tuning_data(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    channel_index: int,
    *,
    seed: int,
) -> ChannelTuningData:
    training_selections = sample_uniform_indices(
        [split.train_count for split in splits],
        limit=MAX_LINEAR_TRAIN_PIXELS,
        seed=seed,
        stream=linear_sample_stream(channel_index, refit=False),
    )
    training_indices_per_image = [
        np.asarray(split.train_indices[positions], dtype=np.int64)
        for split, positions in zip(splits, training_selections, strict=True)
    ]
    feature_count = len(feature_names(channel_index))
    training_total = sum(int(indices.size) for indices in training_indices_per_image)
    validation_total = sum(split.validation_count for split in splits)
    if training_total == 0:
        raise ValueError(
            f"Channel {CHANNEL_ORDER[channel_index]} has no sampled training pixels; "
            "dataset images are too small for the 90/10 split."
        )
    train_features = np.empty((training_total, feature_count), dtype=np.int64)
    train_targets = np.empty(training_total, dtype=np.int64)
    validation_features = np.empty((validation_total, feature_count), dtype=np.int64)
    validation_actual = np.empty(validation_total, dtype=np.int64)
    validation_contexts = np.empty(validation_total, dtype=np.int64)
    train_offset = 0
    validation_offset = 0
    for image, split, selected_indices in zip(
        images, splits, training_indices_per_image, strict=True
    ):
        feature_plane = extract_feature_plane(
            image.image,
            channel_index,
            bit_depth=DEFAULT_BIT_DEPTH,
        )
        target_plane = extract_target_plane(
            image.image,
            channel_index,
            bit_depth=DEFAULT_BIT_DEPTH,
        )
        feature_rows = feature_plane.reshape(-1, feature_count)
        target_rows = target_plane.reshape(-1)
        train_stop = train_offset + int(selected_indices.size)
        train_features[train_offset:train_stop] = feature_rows[selected_indices]
        train_targets[train_offset:train_stop] = target_rows[selected_indices]
        train_offset = train_stop

        validation_indices = split.validation_indices
        validation_stop = validation_offset + int(validation_indices.size)
        actual_flat = np.asarray(image.image[..., channel_index], dtype=np.int64).reshape(-1)
        context_flat = np.asarray(
            compute_context_plane(
                image.image,
                channel_index,
                bit_depth=DEFAULT_BIT_DEPTH,
            ),
            dtype=np.int64,
        ).reshape(-1)
        validation_features[validation_offset:validation_stop] = feature_rows[validation_indices]
        validation_actual[validation_offset:validation_stop] = actual_flat[validation_indices]
        validation_contexts[validation_offset:validation_stop] = context_flat[validation_indices]
        validation_offset = validation_stop
    return ChannelTuningData(
        train_features=train_features,
        train_targets=train_targets,
        validation_features=validation_features,
        validation_actual=validation_actual,
        validation_contexts=validation_contexts,
    )


def _refit_final_models(
    images: Sequence[DatasetImage],
    config: LinearConfig,
    *,
    seed: int,
    progress: ProgressCallback | None,
) -> dict[str, LinearChannelModel]:
    models: dict[str, LinearChannelModel] = {}
    for channel_index, channel_name in enumerate(CHANNEL_ORDER):
        _emit(progress, f"Refitting final channel model {channel_name} on all dataset pixels...")
        features, targets = _prepare_channel_refit_data(
            images,
            channel_index,
            seed=seed,
        )
        fit = fit_linear_channel(
            features,
            targets,
            channel=channel_name,
            config=config,
        )
        models[channel_name] = fit.model
    return models


def _prepare_channel_refit_data(
    images: Sequence[DatasetImage],
    channel_index: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    available_counts = [int(image.image.shape[0]) * int(image.image.shape[1]) for image in images]
    selected_positions = sample_uniform_indices(
        available_counts,
        limit=MAX_LINEAR_TRAIN_PIXELS,
        seed=seed,
        stream=linear_sample_stream(channel_index, refit=True),
    )
    feature_count = len(feature_names(channel_index))
    total = sum(int(positions.size) for positions in selected_positions)
    features = np.empty((total, feature_count), dtype=np.int64)
    targets = np.empty(total, dtype=np.int64)
    offset = 0
    for image, positions in zip(images, selected_positions, strict=True):
        feature_plane = extract_feature_plane(
            image.image,
            channel_index,
            bit_depth=DEFAULT_BIT_DEPTH,
        )
        target_plane = extract_target_plane(
            image.image,
            channel_index,
            bit_depth=DEFAULT_BIT_DEPTH,
        )
        stop = offset + int(positions.size)
        features[offset:stop] = feature_plane.reshape(-1, feature_count)[positions]
        targets[offset:stop] = target_plane.reshape(-1)[positions]
        offset = stop
    return features, targets


def _predict_from_features(
    model: LinearChannelModel,
    features: np.ndarray,
) -> np.ndarray:
    feature_count = int(features.shape[1])
    feature_plane = np.asarray(features, dtype=np.int64).reshape(
        1,
        int(features.shape[0]),
        feature_count,
    )
    predictions = _predict_plane(
        model,
        feature_plane,
        bit_depth=DEFAULT_BIT_DEPTH,
    )
    return np.asarray(predictions, dtype=np.int64).reshape(-1)


def _build_provenance(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    selected: GridConfigResult[LinearConfig],
    grid_results: Sequence[GridConfigResult[LinearConfig]],
    *,
    seed: int,
) -> tuple[LinearBundleProvenance, dict[str, object]]:
    training_available = sum(split.train_count for split in splits)
    total_available = sum(int(image.image.shape[0]) * int(image.image.shape[1]) for image in images)
    training_sampled = min(training_available, MAX_LINEAR_TRAIN_PIXELS)
    refit_sampled = min(total_available, MAX_LINEAR_TRAIN_PIXELS)
    tuning_sampling = build_sampling_metadata(
        rule=LINEAR_TUNING_SAMPLING_RULE,
        rng_description=LINEAR_TUNING_RNG_DESCRIPTION,
        seed=seed,
        max_pixels_per_channel=MAX_LINEAR_TRAIN_PIXELS,
        available_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, training_available),
        sampled_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, training_sampled),
    )
    refit_sampling = build_sampling_metadata(
        rule=LINEAR_REFIT_SAMPLING_RULE,
        rng_description=LINEAR_REFIT_RNG_DESCRIPTION,
        seed=seed,
        max_pixels_per_channel=MAX_LINEAR_TRAIN_PIXELS,
        available_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, total_available),
        sampled_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, refit_sampled),
    )
    sampling_metadata: dict[str, object] = {
        "tuning": tuning_sampling,
        "refit": refit_sampling,
    }
    split_metadata = build_split_metadata(
        images,
        splits,
        seed=seed,
        sampling=sampling_metadata,
    )
    tuning_metadata = build_tuning_metadata(
        method=LINEAR_ID,
        selected=selected,
        results=grid_results,
        config_metadata=lambda config: config.as_metadata(),
        sampling=sampling_metadata,
    )
    provenance = LinearBundleProvenance(
        dataset_files=tuple(image.filename for image in images),
        seed=seed,
        split=split_metadata,
        tuning=tuning_metadata,
        architecture={
            "type": LINEAR_ID,
            "selected_configuration": selected.config.as_metadata(),
        },
    )
    return provenance, sampling_metadata


def _validate_path(path: Path, name: str) -> None:
    if not isinstance(path, Path):
        raise TypeError(f"{name} must be a pathlib.Path; got {type(path).__name__}.")


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


__all__ = [
    "ChannelTuningData",
    "LinearTrainingResult",
    "ProgressCallback",
    "linear_config_sort_key",
    "linear_inference_cost",
    "linear_model_artifact_size_bytes",
    "run_linear_training",
]
