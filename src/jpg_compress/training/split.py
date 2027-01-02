"""Deterministic per-image pixel splits and uniform training sampling.

Implements the in-sample seed-42 90/10 per-image validation split and the
uniform-without-replacement linear, GBDT and masked CNN training samplers of
C-ADR-0005, P-ADR-0002, P-ADR-0003 and P-ADR-0004, with isolated deterministic
NumPy RNG streams for C-ADR-0004 and the training-only contracts of
C-ADR-0006, E-ADR-0004, P-ADR-0001, P-ADR-0005 and P-ADR-0006. This module is
never imported by deployed inference paths.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from jpg_compress.training.gbdt import GBDT_LOSSES, GBDTConfig
from jpg_compress.training.linear import TRAINING_SEED
from jpg_compress.training.masked_cnn import MASKED_CNN_LOSSES, MaskedCNNConfig

SPLIT_VALIDATION_FRACTION: Final = 0.10
SPLIT_TRAIN_FRACTION: Final = 0.90
MAX_LINEAR_TRAIN_PIXELS: Final = 2_000_000
GBDT_TUNING_MAX_PIXELS_PER_CHANNEL: Final = 250_000
GBDT_REFIT_MAX_PIXELS_PER_CHANNEL: Final = 1_000_000
MASKED_CNN_TRAIN_PATCHES_PER_EPOCH: Final = 200_000
MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL: Final = 20_000

SPLIT_STREAM_DOMAIN: Final = 0
LINEAR_TUNING_STREAM_DOMAIN: Final = 1
LINEAR_REFIT_STREAM_DOMAIN: Final = 2
GBDT_TUNING_STREAM_DOMAIN: Final = 3
GBDT_REFIT_STREAM_DOMAIN: Final = 4
MASKED_CNN_TUNING_STREAM_DOMAIN: Final = 5
MASKED_CNN_REFIT_STREAM_DOMAIN: Final = 6
MASKED_CNN_VALIDATION_STREAM_DOMAIN: Final = 7

SPLIT_RULE_DESCRIPTION: Final = (
    "per-image pixel split: n_val = max(1, int(0.10 * height * width)), "
    "n_train = height * width - n_val; validation indices drawn uniformly "
    "without replacement."
)
SPLIT_RNG_DESCRIPTION: Final = (
    "numpy.random.default_rng(numpy.random.SeedSequence([seed, 0, image_index])) "
    "with image_index 0-based in sorted filename order"
)
LINEAR_TUNING_SAMPLING_RULE: Final = (
    "uniform without replacement from the training split, shared by all linear "
    "grid configurations; at most 2,000,000 pixels per channel"
)
LINEAR_REFIT_SAMPLING_RULE: Final = (
    "uniform without replacement from all pixels of all 24 images; at most "
    "2,000,000 pixels per channel"
)
LINEAR_TUNING_RNG_DESCRIPTION: Final = (
    "numpy.random.default_rng(numpy.random.SeedSequence([seed, 1, channel_index])) "
    "with G=0, R=1, B=2"
)
LINEAR_REFIT_RNG_DESCRIPTION: Final = (
    "numpy.random.default_rng(numpy.random.SeedSequence([seed, 2, channel_index])) "
    "with G=0, R=1, B=2"
)
GBDT_TUNING_SAMPLING_RULE: Final = (
    "uniform without replacement from the training split, isolated per channel "
    "and grid configuration; at most 250,000 pixels per channel"
)
GBDT_REFIT_SAMPLING_RULE: Final = (
    "uniform without replacement from all pixels of all 24 images, isolated per "
    "channel and selected configuration; at most 1,000,000 pixels per channel"
)
GBDT_TUNING_RNG_DESCRIPTION: Final = (
    "numpy.random.default_rng(numpy.random.SeedSequence([seed, 3, channel_index, "
    "*gbdt_config_stream_key(config)])) with G=0, R=1, B=2 and a stable "
    "configuration key from the selected hyperparameters"
)
GBDT_REFIT_RNG_DESCRIPTION: Final = (
    "numpy.random.default_rng(numpy.random.SeedSequence([seed, 4, channel_index, "
    "*gbdt_config_stream_key(config)])) with G=0, R=1, B=2 and a stable "
    "configuration key from the selected hyperparameters"
)
MASKED_CNN_TUNING_SAMPLING_RULE: Final = (
    "uniform without replacement causal patches centered on training-split "
    "pixels, isolated per channel, grid configuration and epoch; 200,000 "
    "patches per channel per epoch"
)
MASKED_CNN_VALIDATION_SAMPLING_RULE: Final = (
    "uniform without replacement causal patches centered on validation-split "
    "pixels, isolated per channel and grid configuration; 20,000 patches per "
    "channel"
)
MASKED_CNN_REFIT_SAMPLING_RULE: Final = (
    "uniform without replacement causal patches centered on all pixels of all "
    "24 images, isolated per channel and selected configuration; 200,000 "
    "patches per channel per epoch"
)
MASKED_CNN_TUNING_RNG_DESCRIPTION: Final = (
    "numpy.random.default_rng(numpy.random.SeedSequence([seed, 5, channel_index, "
    "*masked_cnn_config_stream_key(config), epoch])) with G=0, R=1, B=2, a "
    "stable configuration key and zero-based epoch"
)
MASKED_CNN_REFIT_RNG_DESCRIPTION: Final = (
    "numpy.random.default_rng(numpy.random.SeedSequence([seed, 6, channel_index, "
    "*masked_cnn_config_stream_key(config), epoch])) with G=0, R=1, B=2, a "
    "stable configuration key and zero-based epoch"
)
MASKED_CNN_VALIDATION_RNG_DESCRIPTION: Final = (
    "numpy.random.default_rng(numpy.random.SeedSequence([seed, 7, channel_index, "
    "*masked_cnn_config_stream_key(config)])) with G=0, R=1, B=2 and a stable "
    "configuration key"
)


@dataclass(frozen=True, slots=True)
class ImagePixelSplit:
    """Deterministic train/validation flat-pixel split for one image.

    Indices address the image's ``height * width`` pixels flattened in row-major
    order; both arrays are strictly increasing and partition every pixel.
    """

    image_index: int
    pixel_count: int
    validation_indices: np.ndarray
    train_indices: np.ndarray

    @property
    def validation_count(self) -> int:
        """Return the number of validation pixels in this image."""
        return int(self.validation_indices.size)

    @property
    def train_count(self) -> int:
        """Return the number of training pixels in this image."""
        return int(self.train_indices.size)


def split_pixel_indices(
    pixel_count: int,
    *,
    image_index: int,
    seed: int = TRAINING_SEED,
) -> ImagePixelSplit:
    """Split one image's flat pixels into deterministic 90/10 train/validation sets.

    Args:
        pixel_count: Positive number of pixels ``height * width`` in the image.
        image_index: Zero-based image position in sorted filename order.
        seed: Deterministic seed; the protocol default is ``42``.

    Returns:
        The immutable pixel split with sorted flat indices.

    Raises:
        TypeError: If ``pixel_count``, ``image_index`` or ``seed`` is not an
            integer (booleans are rejected).
        ValueError: If ``pixel_count`` is not positive or ``image_index`` is
            negative.
    """
    _validate_int_not_bool(pixel_count, "pixel_count")
    _validate_int_not_bool(image_index, "image_index")
    _validate_seed(seed)
    if pixel_count <= 0:
        raise ValueError(f"pixel_count must be positive; got {pixel_count}.")
    if image_index < 0:
        raise ValueError(f"image_index must be non-negative; got {image_index}.")
    validation_count = max(1, int(SPLIT_VALIDATION_FRACTION * pixel_count))
    rng = np.random.default_rng(np.random.SeedSequence([seed, SPLIT_STREAM_DOMAIN, image_index]))
    validation_indices = np.sort(
        np.asarray(rng.choice(pixel_count, size=validation_count, replace=False), dtype=np.int64)
    )
    mask = np.ones(pixel_count, dtype=bool)
    mask[validation_indices] = False
    train_indices = np.flatnonzero(mask).astype(np.int64, copy=False)
    return ImagePixelSplit(
        image_index=image_index,
        pixel_count=pixel_count,
        validation_indices=validation_indices,
        train_indices=train_indices,
    )


def build_dataset_splits(
    pixel_counts: Sequence[int],
    *,
    seed: int = TRAINING_SEED,
) -> tuple[ImagePixelSplit, ...]:
    """Split every image in sorted filename order using the seed-42 protocol.

    Raises:
        ValueError: If ``pixel_counts`` is empty or contains non-positive
            values.
        TypeError: If any count is not an integer or ``seed`` is invalid.
    """
    if not isinstance(pixel_counts, Sequence) or isinstance(pixel_counts, (str, bytes)):
        raise TypeError("pixel_counts must be a sequence of integer pixel counts.")
    if len(pixel_counts) == 0:
        raise ValueError("pixel_counts must contain at least one image.")
    _validate_seed(seed)
    return tuple(
        split_pixel_indices(count, image_index=index, seed=seed)
        for index, count in enumerate(pixel_counts)
    )


def sample_uniform_indices(
    available_counts: Sequence[int],
    *,
    limit: int,
    seed: int = TRAINING_SEED,
    stream: tuple[int, ...] = (),
) -> tuple[np.ndarray, ...]:
    """Sample local positions uniformly without replacement from image pools.

    Each entry of ``available_counts`` is the size of an image's available
    pool in deterministic sorted image order. The returned arrays contain
    sorted positions into each image's own pool; the caller maps those
    positions to its chosen pixel indices. When the combined pool does not
    exceed ``limit`` every available position is returned.

    Args:
        available_counts: Non-negative available position counts per image.
        limit: Positive maximum number of positions to sample overall.
        seed: Deterministic seed; the protocol default is ``42``.
        stream: Domain-separation integers appended after ``seed`` in
            ``SeedSequence([seed, *stream])``.

    Returns:
        One sorted ``int64`` position array per image.

    Raises:
        TypeError: If inputs have invalid types.
        ValueError: If counts or limit are invalid or the combined pool is
            empty.
    """
    _validate_int_not_bool(limit, "limit")
    _validate_seed(seed)
    if limit <= 0:
        raise ValueError(f"limit must be positive; got {limit}.")
    if not isinstance(available_counts, Sequence) or isinstance(available_counts, (str, bytes)):
        raise TypeError("available_counts must be a sequence of integer counts.")
    if len(available_counts) == 0:
        raise ValueError("available_counts must contain at least one image.")
    counts: list[int] = []
    for index, count in enumerate(available_counts):
        _validate_int_not_bool(count, f"available_counts[{index}]")
        if count < 0:
            raise ValueError(f"available_counts[{index}] must be non-negative; got {count}.")
        counts.append(count)
    total = sum(counts)
    if total == 0:
        raise ValueError("Cannot sample from an empty pixel pool.")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in stream):
        raise TypeError("stream must contain only integers.")
    if total <= limit:
        return tuple(np.arange(count, dtype=np.int64) for count in counts)
    rng = np.random.default_rng(np.random.SeedSequence([seed, *stream]))
    selected = np.asarray(rng.choice(total, size=limit, replace=False), dtype=np.int64)
    selected.sort()
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(np.asarray(counts, dtype=np.int64), out=offsets[1:])
    boundaries = np.searchsorted(selected, offsets, side="left")
    return tuple(
        np.ascontiguousarray(selected[boundaries[index] : boundaries[index + 1]] - offsets[index])
        for index in range(len(counts))
    )


def linear_sample_stream(channel_index: int, *, refit: bool) -> tuple[int, ...]:
    """Return the isolated RNG stream key for one linear sampling stage/channel."""
    _validate_channel_index(channel_index)
    domain = LINEAR_REFIT_STREAM_DOMAIN if refit else LINEAR_TUNING_STREAM_DOMAIN
    return (domain, channel_index)


def gbdt_config_stream_key(config: GBDTConfig) -> tuple[int, ...]:
    """Return the stable integer key isolating one GBDT grid configuration.

    The key encodes the tuned fields in fixed order with exact float ratios so
    reordering grid iteration never changes a configuration's sampling stream.
    """
    if not isinstance(config, GBDTConfig):
        raise TypeError(f"config must be a GBDTConfig; got {type(config).__name__}.")
    return (
        GBDT_LOSSES.index(config.loss),
        *_float_stream_key(config.learning_rate),
        config.max_iter,
        config.max_leaf_nodes,
        config.min_samples_leaf,
        *_float_stream_key(config.l2_regularization),
        config.max_bins,
        int(config.early_stopping),
        config.random_state,
    )


def gbdt_sample_stream(
    channel_index: int,
    *,
    config: GBDTConfig,
    refit: bool,
) -> tuple[int, ...]:
    """Return the isolated RNG stream key for one GBDT stage/channel/config."""
    _validate_channel_index(channel_index)
    domain = GBDT_REFIT_STREAM_DOMAIN if refit else GBDT_TUNING_STREAM_DOMAIN
    return (domain, channel_index, *gbdt_config_stream_key(config))


def masked_cnn_config_stream_key(config: MaskedCNNConfig) -> tuple[int, ...]:
    """Return the stable integer key isolating one masked CNN configuration."""
    if not isinstance(config, MaskedCNNConfig):
        raise TypeError(f"config must be a MaskedCNNConfig; got {type(config).__name__}.")
    return (
        config.layers,
        config.hidden_channels,
        MASKED_CNN_LOSSES.index(config.loss),
        *_float_stream_key(config.learning_rate),
        *_float_stream_key(config.weight_decay),
        config.batch_size,
        config.train_examples_per_channel,
        config.validation_examples_per_channel,
        config.max_epochs,
        config.early_stopping_patience,
        *_float_stream_key(config.gradient_clip_norm),
        config.seed,
    )


def masked_cnn_training_sample_stream(
    channel_index: int,
    *,
    config: MaskedCNNConfig,
    refit: bool,
    epoch: int = 0,
) -> tuple[int, ...]:
    """Return the isolated RNG stream key for CNN training patches at one epoch."""
    _validate_channel_index(channel_index)
    _validate_int_not_bool(epoch, "epoch")
    if epoch < 0:
        raise ValueError(f"epoch must be non-negative; got {epoch}.")
    domain = MASKED_CNN_REFIT_STREAM_DOMAIN if refit else MASKED_CNN_TUNING_STREAM_DOMAIN
    return (domain, channel_index, *masked_cnn_config_stream_key(config), epoch)


def masked_cnn_validation_sample_stream(
    channel_index: int,
    *,
    config: MaskedCNNConfig,
) -> tuple[int, ...]:
    """Return the isolated RNG stream key for CNN validation patches."""
    _validate_channel_index(channel_index)
    return (
        MASKED_CNN_VALIDATION_STREAM_DOMAIN,
        channel_index,
        *masked_cnn_config_stream_key(config),
    )


def _float_stream_key(value: float) -> tuple[int, int]:
    numerator, denominator = float(value).as_integer_ratio()
    return (numerator, denominator)


def _validate_channel_index(channel_index: int) -> None:
    _validate_int_not_bool(channel_index, "channel_index")
    if channel_index not in (0, 1, 2):
        raise ValueError(f"channel_index must be 0, 1 or 2; got {channel_index}.")


def _validate_seed(seed: int) -> None:
    _validate_int_not_bool(seed, "seed")


def _validate_int_not_bool(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")


__all__ = [
    "GBDT_REFIT_MAX_PIXELS_PER_CHANNEL",
    "GBDT_REFIT_RNG_DESCRIPTION",
    "GBDT_REFIT_SAMPLING_RULE",
    "GBDT_TUNING_MAX_PIXELS_PER_CHANNEL",
    "GBDT_TUNING_RNG_DESCRIPTION",
    "GBDT_TUNING_SAMPLING_RULE",
    "LINEAR_REFIT_RNG_DESCRIPTION",
    "LINEAR_REFIT_SAMPLING_RULE",
    "LINEAR_TUNING_RNG_DESCRIPTION",
    "LINEAR_TUNING_SAMPLING_RULE",
    "MASKED_CNN_REFIT_RNG_DESCRIPTION",
    "MASKED_CNN_REFIT_SAMPLING_RULE",
    "MASKED_CNN_TRAIN_PATCHES_PER_EPOCH",
    "MASKED_CNN_TUNING_RNG_DESCRIPTION",
    "MASKED_CNN_TUNING_SAMPLING_RULE",
    "MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL",
    "MASKED_CNN_VALIDATION_RNG_DESCRIPTION",
    "MASKED_CNN_VALIDATION_SAMPLING_RULE",
    "MAX_LINEAR_TRAIN_PIXELS",
    "SPLIT_RNG_DESCRIPTION",
    "SPLIT_RULE_DESCRIPTION",
    "SPLIT_TRAIN_FRACTION",
    "SPLIT_VALIDATION_FRACTION",
    "TRAINING_SEED",
    "ImagePixelSplit",
    "build_dataset_splits",
    "gbdt_config_stream_key",
    "gbdt_sample_stream",
    "linear_sample_stream",
    "masked_cnn_config_stream_key",
    "masked_cnn_training_sample_stream",
    "masked_cnn_validation_sample_stream",
    "sample_uniform_indices",
    "split_pixel_indices",
]
