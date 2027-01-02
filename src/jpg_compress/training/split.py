"""Deterministic per-image pixel splits and uniform training sampling.

Implements the in-sample seed-42 90/10 per-image validation split and the
uniform-without-replacement linear training sampler of C-ADR-0005 and
P-ADR-0002, with isolated deterministic NumPy RNG streams for C-ADR-0004 and
the training-only contracts of C-ADR-0006, E-ADR-0004, P-ADR-0001, P-ADR-0005
and P-ADR-0006. This module is never imported by deployed inference paths.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from jpg_compress.training.linear import TRAINING_SEED

SPLIT_VALIDATION_FRACTION: Final = 0.10
SPLIT_TRAIN_FRACTION: Final = 0.90
MAX_LINEAR_TRAIN_PIXELS: Final = 2_000_000

SPLIT_STREAM_DOMAIN: Final = 0
LINEAR_TUNING_STREAM_DOMAIN: Final = 1
LINEAR_REFIT_STREAM_DOMAIN: Final = 2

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
    _validate_int_not_bool(channel_index, "channel_index")
    if channel_index not in (0, 1, 2):
        raise ValueError(f"channel_index must be 0, 1 or 2; got {channel_index}.")
    domain = LINEAR_REFIT_STREAM_DOMAIN if refit else LINEAR_TUNING_STREAM_DOMAIN
    return (domain, channel_index)


def _validate_seed(seed: int) -> None:
    _validate_int_not_bool(seed, "seed")


def _validate_int_not_bool(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")


__all__ = [
    "LINEAR_REFIT_RNG_DESCRIPTION",
    "LINEAR_REFIT_SAMPLING_RULE",
    "LINEAR_TUNING_RNG_DESCRIPTION",
    "LINEAR_TUNING_SAMPLING_RULE",
    "MAX_LINEAR_TRAIN_PIXELS",
    "SPLIT_RNG_DESCRIPTION",
    "SPLIT_RULE_DESCRIPTION",
    "SPLIT_TRAIN_FRACTION",
    "SPLIT_VALIDATION_FRACTION",
    "TRAINING_SEED",
    "ImagePixelSplit",
    "build_dataset_splits",
    "linear_sample_stream",
    "sample_uniform_indices",
    "split_pixel_indices",
]
