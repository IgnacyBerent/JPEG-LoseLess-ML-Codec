"""GBDT grid selection, validation evaluation and refit orchestration.

Implements the exhaustive 32-configuration gradient-boosted tree grid
selection, deployment-path validation conditional residual entropy/MAE metrics,
deterministic sampling/refit, Q8/threshold quantization bundle metadata
provenance of C-ADR-0002, C-ADR-0004, C-ADR-0005, C-ADR-0006, E-ADR-0004,
P-ADR-0001, P-ADR-0002, P-ADR-0003, P-ADR-0005 and P-ADR-0006. This
training-only module is never imported by deployed predictor, entropy, codec or
format paths.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from jpg_compress.contracts import ModelBundleMetadataSchema
from jpg_compress.entropy.context import (
    CONTEXT_COUNT,
    CONTEXT_MODEL_ID,
    compute_context_plane,
)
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
from jpg_compress.predictors.gbdt import GBDTChannelModel, _predict_plane
from jpg_compress.predictors.registry import GBDT_ID
from jpg_compress.training.dataset import DatasetImage, load_kodak_dataset
from jpg_compress.training.gbdt import (
    TRAINING_SEED,
    GBDTBundleProvenance,
    GBDTConfig,
    enumerate_gbdt_configs,
    fit_gbdt_channel,
    save_gbdt_bundle,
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
    GBDT_REFIT_MAX_PIXELS_PER_CHANNEL,
    GBDT_REFIT_RNG_DESCRIPTION,
    GBDT_REFIT_SAMPLING_RULE,
    GBDT_TUNING_MAX_PIXELS_PER_CHANNEL,
    GBDT_TUNING_RNG_DESCRIPTION,
    GBDT_TUNING_SAMPLING_RULE,
    ImagePixelSplit,
    build_dataset_splits,
    gbdt_sample_stream,
    sample_uniform_indices,
)
from jpg_compress.utils.pixels import CHANNEL_ORDER, DEFAULT_BIT_DEPTH

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class GBDTChannelTuningData:
    """Sampled training and complete validation arrays for one channel."""

    train_features: np.ndarray
    train_targets: np.ndarray
    validation_features: np.ndarray
    validation_actual: np.ndarray
    validation_contexts: np.ndarray


@dataclass(frozen=True, slots=True)
class GBDTTrainingResult:
    """Outcome of one deterministic GBDT selection/refit training run."""

    selected_config: GBDTConfig
    validation_metrics: ValidationMetrics
    grid_results: tuple[GridConfigResult[GBDTConfig], ...]
    metadata: ModelBundleMetadataSchema
    bundle_dir: Path
    models: MappingProxyType[str, GBDTChannelModel]


@dataclass(frozen=True, slots=True)
class _ChannelFeatureCache:
    features: tuple[np.ndarray, ...]
    targets: tuple[np.ndarray, ...]


def gbdt_config_sort_key(config: GBDTConfig) -> ConfigSortKey:
    """Return the documented lexicographic final tie-break key for a config."""
    return (
        config.loss,
        config.learning_rate,
        config.max_iter,
        config.max_leaf_nodes,
        config.min_samples_leaf,
        config.l2_regularization,
        config.max_bins,
        config.early_stopping,
        config.random_state,
    )


def gbdt_model_artifact_size_bytes(model: GBDTChannelModel) -> int:
    """Return deterministic quantized artifact storage bytes for one channel."""
    size = int(np.dtype(np.int32).itemsize)
    for tree in model.trees:
        size += int(tree.feature_index.nbytes)
        size += int(tree.threshold_q16.nbytes)
        size += int(tree.left_child.nbytes)
        size += int(tree.right_child.nbytes)
        size += int(tree.leaf_value_q8.nbytes)
        size += int(tree.is_leaf.nbytes)
    return size


def gbdt_inference_cost(model: GBDTChannelModel) -> float:
    """Return a deterministic lower-is-faster inference work estimate.

    Every tree traversal visits one root-to-leaf path; total node count is a
    deterministic upper-bound proxy that orders ensembles consistently.
    """
    return float(sum(int(tree.is_leaf.shape[0]) for tree in model.trees))


def run_gbdt_training(
    *,
    dataset_dir: Path = Path("dataset"),
    models_root: Path = Path("models"),
    version: str = DEFAULT_VERSION,
    seed: int = TRAINING_SEED,
    configs: Sequence[GBDTConfig] | None = None,
    progress: ProgressCallback | None = None,
) -> GBDTTrainingResult:
    """Run deterministic GBDT training, selection, refit and bundle export.

    Args:
        dataset_dir: Directory containing exactly the 24 Kodak PNG images.
        models_root: Root directory for ``gbdt/<version>/`` artifacts.
        version: Safe bundle version path component, default ``v1``.
        seed: Deterministic protocol seed; default and fixed protocol seed is
            ``42``.
        configs: Optional explicit configs for tiny synthetic tests; defaults
            to all 32 exhaustive grid configurations.
        progress: Optional callback receiving human-readable progress lines.

    Returns:
        Selected configuration, validation metrics, full grid results, written
        metadata and validated bundle directory.

    Raises:
        TypeError: If options have invalid types.
        ValueError: If the dataset, configs or artifact metadata are invalid.
    """
    _validate_path(models_root, "models_root")
    bundle_directory(models_root, GBDT_ID, version)
    config_list = _resolve_configs(configs)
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
        config_key=gbdt_config_sort_key,
    )
    _emit(
        progress,
        "Selected gbdt configuration "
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
    _emit(progress, f"Writing gbdt bundle to {models_root / GBDT_ID / version}...")
    save_gbdt_bundle(
        models_root,
        final_models,
        version=version,
        provenance=provenance,
    )
    bundle_dir = bundle_directory(models_root, GBDT_ID, version)
    metadata = validate_bundle(
        bundle_dir,
        expected_method=GBDT_ID,
        expected_version=version,
    )
    _emit(
        progress,
        f"Validated bundle {bundle_dir} (bundle hash {metadata.bundle_hash}, "
        f"sampling stages: {', '.join(sampling_metadata)}).",
    )
    return GBDTTrainingResult(
        selected_config=selected.config,
        validation_metrics=selected.validation_metrics,
        grid_results=tuple(grid_results),
        metadata=metadata,
        bundle_dir=bundle_dir,
        models=MappingProxyType(final_models),
    )


def _resolve_configs(configs: Sequence[GBDTConfig] | None) -> tuple[GBDTConfig, ...]:
    if configs is None:
        return enumerate_gbdt_configs()
    if not isinstance(configs, Sequence) or isinstance(configs, (str, bytes)):
        raise TypeError("configs must be a sequence of GBDTConfig values or None.")
    resolved = tuple(configs)
    if len(resolved) == 0:
        raise ValueError("GBDT training requires at least one grid configuration.")
    for config in resolved:
        if not isinstance(config, GBDTConfig):
            raise TypeError(
                f"Grid configs must be GBDTConfig instances; got {type(config).__name__}."
            )
    return resolved


def _evaluate_grid_channels(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    configs: Sequence[GBDTConfig],
    *,
    seed: int,
    progress: ProgressCallback | None,
) -> dict[str, list[tuple[ChannelValidationMetrics, int, float]]]:
    results: dict[str, list[tuple[ChannelValidationMetrics, int, float]]] = {}
    for channel_index, channel_name in enumerate(CHANNEL_ORDER):
        _emit(progress, f"Preparing GBDT features for channel {channel_name}...")
        cache = _build_channel_feature_cache(images, channel_index)
        validation = _build_validation_arrays(images, splits, channel_index, cache)
        channel_entries: list[tuple[ChannelValidationMetrics, int, float]] = []
        for config_index, config in enumerate(configs):
            _emit(
                progress,
                f"Channel {channel_name}: evaluating GBDT config "
                f"{config_index + 1}/{len(configs)}.",
            )
            selected_indices = _sample_gbdt_indices(
                splits,
                channel_index,
                config,
                refit=False,
                seed=seed,
            )
            train_features, train_targets = _gather_training_samples(
                cache,
                selected_indices,
            )
            fit = fit_gbdt_channel(
                train_features,
                train_targets,
                channel=channel_name,
                config=config,
            )
            metrics = _evaluate_channel_predictions(
                channel_name,
                fit.model,
                validation,
            )
            channel_entries.append(
                (
                    metrics,
                    gbdt_model_artifact_size_bytes(fit.model),
                    gbdt_inference_cost(fit.model),
                )
            )
        results[channel_name] = channel_entries
        _emit(progress, f"Finished validating GBDT channel {channel_name}.")
    return results


def _assemble_grid_results(
    configs: Sequence[GBDTConfig],
    channel_results: Mapping[str, list[tuple[ChannelValidationMetrics, int, float]]],
) -> list[GridConfigResult[GBDTConfig]]:
    results: list[GridConfigResult[GBDTConfig]] = []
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


def _build_channel_feature_cache(
    images: Sequence[DatasetImage],
    channel_index: int,
) -> _ChannelFeatureCache:
    feature_count = len(feature_names(channel_index))
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for image in images:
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
        features.append(
            np.asarray(feature_plane.reshape(-1, feature_count), dtype=np.int64),
        )
        targets.append(np.asarray(target_plane.reshape(-1), dtype=np.int64))
    return _ChannelFeatureCache(features=tuple(features), targets=tuple(targets))


def _build_validation_arrays(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    channel_index: int,
    cache: _ChannelFeatureCache,
) -> GBDTChannelTuningData:
    feature_parts: list[np.ndarray] = []
    actual_parts: list[np.ndarray] = []
    context_parts: list[np.ndarray] = []
    for image, split, features in zip(images, splits, cache.features, strict=True):
        validation_indices = split.validation_indices
        feature_parts.append(features[validation_indices])
        actual_parts.append(
            np.asarray(image.image[..., channel_index], dtype=np.int64).reshape(-1)[
                validation_indices
            ]
        )
        context_parts.append(
            np.asarray(
                compute_context_plane(
                    image.image,
                    channel_index,
                    bit_depth=DEFAULT_BIT_DEPTH,
                ),
                dtype=np.int64,
            ).reshape(-1)[validation_indices]
        )
    feature_count = int(cache.features[0].shape[1])
    return GBDTChannelTuningData(
        train_features=np.empty((0, feature_count), dtype=np.int64),
        train_targets=np.empty((0,), dtype=np.int64),
        validation_features=np.concatenate(feature_parts, axis=0),
        validation_actual=np.concatenate(actual_parts, axis=0),
        validation_contexts=np.concatenate(context_parts, axis=0),
    )


def _sample_gbdt_indices(
    splits: Sequence[ImagePixelSplit],
    channel_index: int,
    config: GBDTConfig,
    *,
    refit: bool,
    seed: int,
) -> tuple[np.ndarray, ...]:
    if refit:
        available_counts = [split.pixel_count for split in splits]
        return sample_uniform_indices(
            available_counts,
            limit=GBDT_REFIT_MAX_PIXELS_PER_CHANNEL,
            seed=seed,
            stream=gbdt_sample_stream(channel_index, config=config, refit=True),
        )
    selections = sample_uniform_indices(
        [split.train_count for split in splits],
        limit=GBDT_TUNING_MAX_PIXELS_PER_CHANNEL,
        seed=seed,
        stream=gbdt_sample_stream(channel_index, config=config, refit=False),
    )
    return tuple(
        np.asarray(split.train_indices[positions], dtype=np.int64)
        for split, positions in zip(splits, selections, strict=True)
    )


def _gather_training_samples(
    cache: _ChannelFeatureCache,
    selected_indices: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    feature_count = int(cache.features[0].shape[1])
    total = sum(int(indices.size) for indices in selected_indices)
    features = np.empty((total, feature_count), dtype=np.int64)
    targets = np.empty(total, dtype=np.int64)
    offset = 0
    for image_features, image_targets, indices in zip(
        cache.features,
        cache.targets,
        selected_indices,
        strict=True,
    ):
        stop = offset + int(indices.size)
        features[offset:stop] = image_features[indices]
        targets[offset:stop] = image_targets[indices]
        offset = stop
    return features, targets


def _prepare_channel_tuning_data(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    channel_index: int,
    config: GBDTConfig | None = None,
    *,
    seed: int = TRAINING_SEED,
) -> GBDTChannelTuningData:
    resolved_config = _resolve_single_config(config)
    cache = _build_channel_feature_cache(images, channel_index)
    validation = _build_validation_arrays(images, splits, channel_index, cache)
    selected_indices = _sample_gbdt_indices(
        splits,
        channel_index,
        resolved_config,
        refit=False,
        seed=seed,
    )
    train_features, train_targets = _gather_training_samples(cache, selected_indices)
    return GBDTChannelTuningData(
        train_features=train_features,
        train_targets=train_targets,
        validation_features=validation.validation_features,
        validation_actual=validation.validation_actual,
        validation_contexts=validation.validation_contexts,
    )


def _prepare_channel_refit_data(
    images: Sequence[DatasetImage],
    channel_index: int,
    config: GBDTConfig | None = None,
    *,
    seed: int = TRAINING_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    resolved_config = _resolve_single_config(config)
    available_counts = [int(image.image.shape[0]) * int(image.image.shape[1]) for image in images]
    selected_indices = sample_uniform_indices(
        available_counts,
        limit=GBDT_REFIT_MAX_PIXELS_PER_CHANNEL,
        seed=seed,
        stream=gbdt_sample_stream(channel_index, config=resolved_config, refit=True),
    )
    feature_count = len(feature_names(channel_index))
    total = sum(int(indices.size) for indices in selected_indices)
    features = np.empty((total, feature_count), dtype=np.int64)
    targets = np.empty(total, dtype=np.int64)
    offset = 0
    for image, indices in zip(images, selected_indices, strict=True):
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
        stop = offset + int(indices.size)
        features[offset:stop] = feature_plane.reshape(-1, feature_count)[indices]
        targets[offset:stop] = target_plane.reshape(-1)[indices]
        offset = stop
    return features, targets


def _predict_from_features(
    model: GBDTChannelModel,
    features: np.ndarray,
) -> np.ndarray:
    feature_plane = np.asarray(features, dtype=np.int64).reshape(
        1,
        int(features.shape[0]),
        int(features.shape[1]),
    )
    predictions = _predict_plane(
        model,
        feature_plane,
        bit_depth=DEFAULT_BIT_DEPTH,
    )
    return np.asarray(predictions, dtype=np.int64).reshape(-1)


def _evaluate_channel_predictions(
    channel: str,
    model: GBDTChannelModel,
    validation: GBDTChannelTuningData,
) -> ChannelValidationMetrics:
    predictions = _predict_from_features(model, validation.validation_features)
    residuals = validation.validation_actual - predictions
    return ChannelValidationMetrics(
        channel=channel,
        entropy=conditional_residual_entropy(residuals, validation.validation_contexts),
        mae=mean_absolute_error(residuals),
        sample_count=int(residuals.size),
    )


def _refit_final_models(
    images: Sequence[DatasetImage],
    config: GBDTConfig,
    *,
    seed: int,
    progress: ProgressCallback | None,
) -> dict[str, GBDTChannelModel]:
    models: dict[str, GBDTChannelModel] = {}
    for channel_index, channel_name in enumerate(CHANNEL_ORDER):
        _emit(progress, f"Refitting final GBDT channel model {channel_name} on all pixels...")
        features, targets = _prepare_channel_refit_data(
            images,
            channel_index,
            config,
            seed=seed,
        )
        fit = fit_gbdt_channel(
            features,
            targets,
            channel=channel_name,
            config=config,
        )
        models[channel_name] = fit.model
    return models


def _build_provenance(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    selected: GridConfigResult[GBDTConfig],
    grid_results: Sequence[GridConfigResult[GBDTConfig]],
    *,
    seed: int,
) -> tuple[GBDTBundleProvenance, dict[str, object]]:
    training_available = sum(split.train_count for split in splits)
    total_available = sum(split.pixel_count for split in splits)
    tuning_sampled = min(training_available, GBDT_TUNING_MAX_PIXELS_PER_CHANNEL)
    refit_sampled = min(total_available, GBDT_REFIT_MAX_PIXELS_PER_CHANNEL)
    tuning_sampling = build_sampling_metadata(
        rule=GBDT_TUNING_SAMPLING_RULE,
        rng_description=GBDT_TUNING_RNG_DESCRIPTION,
        seed=seed,
        max_pixels_per_channel=GBDT_TUNING_MAX_PIXELS_PER_CHANNEL,
        available_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, training_available),
        sampled_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, tuning_sampled),
    )
    refit_sampling = build_sampling_metadata(
        rule=GBDT_REFIT_SAMPLING_RULE,
        rng_description=GBDT_REFIT_RNG_DESCRIPTION,
        seed=seed,
        max_pixels_per_channel=GBDT_REFIT_MAX_PIXELS_PER_CHANNEL,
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
        method=GBDT_ID,
        selected=selected,
        results=grid_results,
        config_metadata=lambda config: config.as_metadata(),
        sampling=sampling_metadata,
    )
    provenance = GBDTBundleProvenance(
        dataset_files=tuple(image.filename for image in images),
        seed=seed,
        split=split_metadata,
        tuning=tuning_metadata,
        architecture={
            "type": GBDT_ID,
            "selected_configuration": selected.config.as_metadata(),
            "validation_context_model": CONTEXT_MODEL_ID,
            "validation_context_count": CONTEXT_COUNT,
        },
        hyperparameters=selected.config.as_metadata(),
    )
    return provenance, sampling_metadata


def _resolve_single_config(config: GBDTConfig | None) -> GBDTConfig:
    if config is None:
        return enumerate_gbdt_configs()[0]
    if not isinstance(config, GBDTConfig):
        raise TypeError(f"config must be a GBDTConfig; got {type(config).__name__}.")
    return config


def _validate_path(path: Path, name: str) -> None:
    if not isinstance(path, Path):
        raise TypeError(f"{name} must be a pathlib.Path; got {type(path).__name__}.")


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


__all__ = [
    "GBDTChannelTuningData",
    "GBDTTrainingResult",
    "ProgressCallback",
    "gbdt_config_sort_key",
    "gbdt_inference_cost",
    "gbdt_model_artifact_size_bytes",
    "run_gbdt_training",
]
