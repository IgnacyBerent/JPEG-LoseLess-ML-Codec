from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from jpg_compress.training.gbdt import GBDTConfig, enumerate_gbdt_configs
from jpg_compress.training.masked_cnn import MaskedCNNConfig, enumerate_masked_cnn_configs
from jpg_compress.training.split import (
    GBDT_REFIT_MAX_PIXELS_PER_CHANNEL,
    GBDT_REFIT_SAMPLING_RULE,
    GBDT_TUNING_MAX_PIXELS_PER_CHANNEL,
    GBDT_TUNING_SAMPLING_RULE,
    LINEAR_REFIT_SAMPLING_RULE,
    LINEAR_REFIT_STREAM_DOMAIN,
    LINEAR_TUNING_SAMPLING_RULE,
    LINEAR_TUNING_STREAM_DOMAIN,
    MASKED_CNN_REFIT_SAMPLING_RULE,
    MASKED_CNN_TRAIN_PATCHES_PER_EPOCH,
    MASKED_CNN_TUNING_SAMPLING_RULE,
    MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL,
    MASKED_CNN_VALIDATION_SAMPLING_RULE,
    MAX_LINEAR_TRAIN_PIXELS,
    SPLIT_VALIDATION_FRACTION,
    TRAINING_SEED,
    build_dataset_splits,
    gbdt_config_stream_key,
    gbdt_sample_stream,
    linear_sample_stream,
    masked_cnn_config_stream_key,
    masked_cnn_training_sample_stream,
    masked_cnn_validation_sample_stream,
    sample_uniform_indices,
    split_pixel_indices,
)
from tests.factories import DEFAULT_SEED


@pytest.mark.parametrize(
    ("pixel_count", "expected_validation", "expected_train"),
    [
        (1, 1, 0),
        (9, 1, 8),
        (10, 1, 9),
        (20, 2, 18),
        (100, 10, 90),
        (101, 10, 91),
    ],
    ids=["one", "nine", "ten", "twenty", "hundred", "hundred-one"],
)
def test_split_pixel_indices_uses_formula_counts_and_partitions_all_pixels_passes(
    pixel_count: int,
    expected_validation: int,
    expected_train: int,
) -> None:
    split = split_pixel_indices(pixel_count, image_index=3, seed=TRAINING_SEED)

    assert split.image_index == 3
    assert split.pixel_count == pixel_count
    assert split.validation_count == max(1, int(SPLIT_VALIDATION_FRACTION * pixel_count))
    assert split.validation_count == expected_validation
    assert split.train_count == expected_train
    assert split.validation_indices.dtype == np.int64
    assert split.train_indices.dtype == np.int64
    assert np.all(np.diff(split.validation_indices) > 0)
    assert np.all(np.diff(split.train_indices) > 0)
    assert np.intersect1d(split.validation_indices, split.train_indices).size == 0
    combined = np.sort(np.concatenate((split.validation_indices, split.train_indices)))
    np.testing.assert_array_equal(combined, np.arange(pixel_count, dtype=np.int64))


def test_build_dataset_splits_splits_every_image_in_order_with_both_splits_passes() -> None:
    pixel_counts = [12, 25, 40]

    splits = build_dataset_splits(pixel_counts, seed=TRAINING_SEED)

    assert tuple(split.image_index for split in splits) == (0, 1, 2)
    assert tuple(split.pixel_count for split in splits) == (12, 25, 40)
    for index, (split, count) in enumerate(zip(splits, pixel_counts, strict=True)):
        expected = split_pixel_indices(count, image_index=index, seed=TRAINING_SEED)
        assert split.validation_count >= 1
        assert split.train_count >= 1
        np.testing.assert_array_equal(split.validation_indices, expected.validation_indices)
        np.testing.assert_array_equal(split.train_indices, expected.train_indices)


def test_split_is_deterministic_for_seed_42_and_changes_when_seed_is_altered_passes() -> None:
    first = split_pixel_indices(1000, image_index=5, seed=TRAINING_SEED)
    second = split_pixel_indices(1000, image_index=5, seed=TRAINING_SEED)
    altered = split_pixel_indices(1000, image_index=5, seed=TRAINING_SEED + 1)

    assert TRAINING_SEED == DEFAULT_SEED == 42
    np.testing.assert_array_equal(first.validation_indices, second.validation_indices)
    np.testing.assert_array_equal(first.train_indices, second.train_indices)
    assert not np.array_equal(first.validation_indices, altered.validation_indices)
    assert not np.array_equal(first.train_indices, altered.train_indices)

    dataset_first = build_dataset_splits([100, 200], seed=TRAINING_SEED)
    dataset_second = build_dataset_splits([100, 200], seed=TRAINING_SEED)
    dataset_altered = build_dataset_splits([100, 200], seed=TRAINING_SEED + 1)
    for left, right, altered_split in zip(
        dataset_first, dataset_second, dataset_altered, strict=True
    ):
        np.testing.assert_array_equal(left.validation_indices, right.validation_indices)
        assert not np.array_equal(left.validation_indices, altered_split.validation_indices)


def test_sample_uniform_indices_respects_limit_sorted_subsets_and_isolated_streams_passes() -> None:
    counts = [5, 0, 7, 3]

    full = sample_uniform_indices(counts, limit=100, seed=TRAINING_SEED, stream=(1, 0))
    assert tuple(array.dtype for array in full) == (np.dtype(np.int64),) * len(counts)
    for array, count in zip(full, counts, strict=True):
        np.testing.assert_array_equal(array, np.arange(count, dtype=np.int64))

    first = sample_uniform_indices(counts, limit=6, seed=TRAINING_SEED, stream=(1, 0))
    second = sample_uniform_indices(counts, limit=6, seed=TRAINING_SEED, stream=(1, 0))
    other_stream = sample_uniform_indices(counts, limit=6, seed=TRAINING_SEED, stream=(2, 0))
    assert sum(int(array.size) for array in first) == 6
    for array, count in zip(first, counts, strict=True):
        assert array.dtype == np.int64
        assert np.all(np.diff(array) > 0)
        assert bool(np.all(array >= 0))
        assert bool(np.all(array < count))
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)
    assert any(
        not np.array_equal(left, right) for left, right in zip(first, other_stream, strict=True)
    )

    rng = np.random.default_rng(np.random.SeedSequence([TRAINING_SEED, 1, 0]))
    selected = np.sort(np.asarray(rng.choice(15, size=6, replace=False), dtype=np.int64))
    offsets = np.cumsum([0, *counts])
    expected = tuple(
        selected[(selected >= offsets[index]) & (selected < offsets[index + 1])] - offsets[index]
        for index in range(len(counts))
    )
    for actual, oracle in zip(first, expected, strict=True):
        np.testing.assert_array_equal(actual, oracle)


def test_linear_sample_stream_isolates_tuning_refit_and_channels_passes() -> None:
    assert MAX_LINEAR_TRAIN_PIXELS == 2_000_000
    assert "uniform without replacement" in LINEAR_TUNING_SAMPLING_RULE
    assert "all pixels" in LINEAR_REFIT_SAMPLING_RULE
    keys = {
        linear_sample_stream(channel_index, refit=refit)
        for channel_index in range(3)
        for refit in (False, True)
    }
    assert len(keys) == 6
    for channel_index in range(3):
        assert linear_sample_stream(channel_index, refit=False) == (
            LINEAR_TUNING_STREAM_DOMAIN,
            channel_index,
        )
        assert linear_sample_stream(channel_index, refit=True) == (
            LINEAR_REFIT_STREAM_DOMAIN,
            channel_index,
        )


def test_split_pixel_indices_rejects_invalid_inputs_fails() -> None:
    boolean_value: int = True
    with pytest.raises(ValueError, match="pixel_count must be positive"):
        split_pixel_indices(0, image_index=0)
    with pytest.raises(ValueError, match="image_index must be non-negative"):
        split_pixel_indices(10, image_index=-1)
    with pytest.raises(TypeError, match="pixel_count must be an integer"):
        split_pixel_indices(boolean_value, image_index=0)
    with pytest.raises(TypeError, match="seed must be an integer"):
        split_pixel_indices(10, image_index=0, seed=boolean_value)


def test_sample_uniform_indices_rejects_invalid_inputs_fails() -> None:
    with pytest.raises(ValueError, match="at least one image"):
        sample_uniform_indices([], limit=10)
    with pytest.raises(ValueError, match="empty pixel pool"):
        sample_uniform_indices([0], limit=10)
    with pytest.raises(ValueError, match="limit must be positive"):
        sample_uniform_indices([5], limit=0)
    with pytest.raises(ValueError, match="must be non-negative"):
        sample_uniform_indices([-1], limit=2)
    with pytest.raises(TypeError, match="stream must contain only integers"):
        sample_uniform_indices([5], limit=2, stream=(1, cast(int, "bad")))
    with pytest.raises(TypeError, match="available_counts must be a sequence"):
        sample_uniform_indices(cast(list[int], "abc"), limit=2)


def test_build_dataset_splits_and_linear_stream_reject_invalid_inputs_fails() -> None:
    boolean_value: int = True
    with pytest.raises(ValueError, match="at least one image"):
        build_dataset_splits([])
    with pytest.raises(TypeError, match="sequence of integer pixel counts"):
        build_dataset_splits(cast(list[int], "abc"))
    with pytest.raises(ValueError, match="pixel_count must be positive"):
        build_dataset_splits([0])
    with pytest.raises(ValueError, match="channel_index must be 0, 1 or 2"):
        linear_sample_stream(3, refit=False)
    with pytest.raises(TypeError, match="channel_index must be an integer"):
        linear_sample_stream(boolean_value, refit=False)


def test_gbdt_sampling_constants_and_stream_keys_isolated_by_stage_channel_config_passes() -> None:
    configs = enumerate_gbdt_configs()
    first, second = configs[0], configs[1]

    assert GBDT_TUNING_MAX_PIXELS_PER_CHANNEL == 250_000
    assert GBDT_REFIT_MAX_PIXELS_PER_CHANNEL == 1_000_000
    assert "training split" in GBDT_TUNING_SAMPLING_RULE
    assert "250,000" in GBDT_TUNING_SAMPLING_RULE
    assert "all pixels" in GBDT_REFIT_SAMPLING_RULE
    assert "1,000,000" in GBDT_REFIT_SAMPLING_RULE
    assert gbdt_config_stream_key(first) == gbdt_config_stream_key(replace(first))
    assert gbdt_config_stream_key(first) != gbdt_config_stream_key(second)

    keys = {
        gbdt_sample_stream(channel_index, config=config, refit=refit)
        for channel_index in range(3)
        for config in (first, second)
        for refit in (False, True)
    }

    assert len(keys) == 12
    assert gbdt_sample_stream(0, config=first, refit=False) != gbdt_sample_stream(
        0,
        config=first,
        refit=True,
    )
    assert gbdt_sample_stream(0, config=first, refit=False) != gbdt_sample_stream(
        1,
        config=first,
        refit=False,
    )


def test_masked_cnn_sampling_constants_and_stream_keys_isolated_passes() -> None:
    configs = enumerate_masked_cnn_configs()
    first, second = configs[0], configs[1]

    assert MASKED_CNN_TRAIN_PATCHES_PER_EPOCH == 200_000
    assert MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL == 20_000
    assert "training-split" in MASKED_CNN_TUNING_SAMPLING_RULE
    assert "200,000" in MASKED_CNN_TUNING_SAMPLING_RULE
    assert "validation-split" in MASKED_CNN_VALIDATION_SAMPLING_RULE
    assert "20,000" in MASKED_CNN_VALIDATION_SAMPLING_RULE
    assert "all pixels" in MASKED_CNN_REFIT_SAMPLING_RULE
    assert masked_cnn_config_stream_key(first) == masked_cnn_config_stream_key(replace(first))
    assert masked_cnn_config_stream_key(first) != masked_cnn_config_stream_key(second)

    training_keys = {
        masked_cnn_training_sample_stream(
            channel_index,
            config=config,
            refit=refit,
            epoch=epoch,
        )
        for channel_index in range(3)
        for config in (first, second)
        for refit in (False, True)
        for epoch in (0, 1)
    }
    validation_keys = {
        masked_cnn_validation_sample_stream(channel_index, config=config)
        for channel_index in range(3)
        for config in (first, second)
    }

    assert len(training_keys) == 24
    assert len(validation_keys) == 6
    assert training_keys.isdisjoint(validation_keys)
    assert masked_cnn_training_sample_stream(
        0,
        config=first,
        refit=False,
    ) == masked_cnn_training_sample_stream(0, config=first, refit=False, epoch=0)
    assert masked_cnn_training_sample_stream(
        0,
        config=first,
        refit=False,
        epoch=0,
    ) != masked_cnn_training_sample_stream(0, config=first, refit=False, epoch=1)
    assert masked_cnn_training_sample_stream(
        0,
        config=first,
        refit=False,
    ) != masked_cnn_training_sample_stream(0, config=first, refit=True)


def test_gbdt_and_masked_cnn_stream_keys_validate_inputs_fails() -> None:
    gbdt_config = enumerate_gbdt_configs()[0]
    masked_config = enumerate_masked_cnn_configs()[0]
    boolean_value: int = True

    with pytest.raises(TypeError, match="config must be a GBDTConfig"):
        gbdt_config_stream_key(cast(GBDTConfig, object()))
    with pytest.raises(TypeError, match="config must be a MaskedCNNConfig"):
        masked_cnn_config_stream_key(cast(MaskedCNNConfig, object()))
    with pytest.raises(ValueError, match="channel_index must be 0, 1 or 2"):
        gbdt_sample_stream(3, config=gbdt_config, refit=False)
    with pytest.raises(TypeError, match="channel_index must be an integer"):
        gbdt_sample_stream(boolean_value, config=gbdt_config, refit=False)
    with pytest.raises(ValueError, match="epoch must be non-negative"):
        masked_cnn_training_sample_stream(0, config=masked_config, refit=False, epoch=-1)
    with pytest.raises(TypeError, match="epoch must be an integer"):
        masked_cnn_training_sample_stream(
            0,
            config=masked_config,
            refit=False,
            epoch=boolean_value,
        )
    with pytest.raises(ValueError, match="channel_index must be 0, 1 or 2"):
        masked_cnn_validation_sample_stream(3, config=masked_config)
