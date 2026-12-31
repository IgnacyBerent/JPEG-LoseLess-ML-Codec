from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from jpg_compress.predictors.loco_i import (
    MED_OFFSETS,
    LocoIPredictor,
    med_predict,
    predict_channel,
    predict_pixel,
    residual,
)
from jpg_compress.utils.pixels import (
    CHANNEL_B,
    CHANNEL_G,
    CHANNEL_R,
    DEFAULT_BIT_DEPTH,
    LEFT,
    NORTH,
    NORTH_EAST,
    NORTH_WEST,
    Cursor,
    boundary_fallback,
    extract_causal_neighborhood,
    iter_channel_traversal,
    iter_traversal,
)
from tests.factories import (
    DEFAULT_SEED,
    build_causal_buffer,
    build_image,
    build_sample_image,
    mutate_non_causal,
)

CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)


@pytest.mark.parametrize(
    ("left", "north", "north_west", "expected"),
    [
        (100, 50, 150, 50),
        (100, 50, 20, 100),
        (100, 50, 70, 80),
        (40, 90, 70, 60),
        (-5, 10, 20, 0),
        (300, 200, 100, 255),
    ],
    ids=[
        "c-above-max",
        "c-below-min",
        "linear",
        "linear-reversed",
        "clamp-low",
        "clamp-high",
    ],
)
def test_med_offsets_and_med_predict_golden_passes(
    left: int, north: int, north_west: int, expected: int
) -> None:
    assert MED_OFFSETS == (LEFT, NORTH, NORTH_WEST, NORTH_EAST)
    prediction = med_predict(left, north, north_west)
    assert prediction == expected
    assert isinstance(prediction, int)
    assert not isinstance(prediction, bool)


def test_residual_wrapper_and_trusted_prediction_clamping_passes() -> None:
    assert residual(200, 120) == 80
    assert residual(10, 30) == -20
    assert residual(0, 0) == 0

    high = np.zeros((2, 2, 3), dtype=np.uint8)
    high[0, 0, CHANNEL_G] = 0
    high[0, 1, CHANNEL_G] = 255
    high[1, 0, CHANNEL_G] = 255
    low = np.zeros((2, 2, 3), dtype=np.uint8)
    low[0, 0, CHANNEL_G] = 255
    low[0, 1, CHANNEL_G] = 0
    low[1, 0, CHANNEL_G] = 0
    predictor = LocoIPredictor()
    assert predictor.predict_trusted(high, (CHANNEL_G, 1, 1)) == 255
    assert predictor.predict_trusted(low, (CHANNEL_G, 1, 1)) == 0

    tiny = build_image(height=1, width=1, seed=DEFAULT_SEED)
    fallback = boundary_fallback(DEFAULT_BIT_DEPTH)
    assert fallback == 128
    for channel in CHANNELS:
        assert predict_pixel(tiny, (channel, 0, 0)) == fallback


@pytest.mark.parametrize(
    ("height", "width", "image_kind"),
    [(3, 4, "random"), (2, 2, "saturated")],
    ids=["random", "edge-values"],
)
def test_predict_pixel_and_batch_match_streaming_over_boundary_shapes_passes(
    height: int, width: int, image_kind: str
) -> None:
    buffer = build_sample_image(height, width, kind=image_kind, seed=DEFAULT_SEED)
    before = buffer.copy()
    for channel in CHANNELS:
        plane = predict_channel(buffer, channel)
        assert plane.dtype == np.int64
        assert plane.shape == (height, width)
        for cursor in iter_channel_traversal(height, width, channel):
            _, row, col = cursor
            left, north, north_west, _ = extract_causal_neighborhood(buffer, cursor, MED_OFFSETS)
            expected = med_predict(left, north, north_west)
            prediction = predict_pixel(buffer, cursor)
            assert prediction == expected
            assert 0 <= prediction <= 255
            assert int(plane[row, col]) == prediction
    np.testing.assert_array_equal(buffer, before)


@pytest.mark.parametrize(
    "operation",
    [predict_pixel, LocoIPredictor().predict],
    ids=["predict-pixel", "loco-i-predictor-predict"],
)
def test_public_predictor_entry_points_reject_malformed_inputs_fails(
    operation: Callable[..., int],
) -> None:
    buffer = build_image(height=2, width=2, seed=DEFAULT_SEED)
    for malformed, cursor, bit_depth, error, message in (
        ([[[0, 0, 0]]], (CHANNEL_G, 0, 0), 8, TypeError, r"must be a numpy\.ndarray"),
        (buffer, (CHANNEL_G, 2, 0), 8, ValueError, r"outside a 2x2 image"),
        (buffer, (CHANNEL_G, 0, 0), 16, ValueError, r"Unsupported bit depth: 16"),
    ):
        with pytest.raises(error, match=message):
            operation(cast(np.ndarray, malformed), cursor, bit_depth=bit_depth)


def test_predictions_ignore_current_future_and_later_channel_values_passes() -> None:
    sentinel = 255
    for channel in CHANNELS:
        cursor: Cursor = (channel, 2, 3)
        buffer = build_causal_buffer(
            height=4, width=5, cursor=cursor, seed=DEFAULT_SEED, sentinel=sentinel
        )
        neighbors = extract_causal_neighborhood(buffer, cursor, MED_OFFSETS)
        left, north, north_west, _north_east = neighbors
        prediction = predict_pixel(buffer, cursor)
        assert sentinel not in neighbors
        assert prediction == med_predict(left, north, north_west)
        mutated = mutate_non_causal(buffer, cursor)
        assert predict_pixel(mutated, cursor) == prediction
        assert int(predict_channel(mutated, channel)[2, 3]) == prediction

    height, width = 2, 3
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    original_planes = {channel: predict_channel(buffer, channel) for channel in CHANNELS}
    for cursor in iter_traversal(height, width):
        channel, row, col = cursor
        mutated = mutate_non_causal(buffer, cursor)
        expected = int(original_planes[channel][row, col])
        assert predict_pixel(mutated, cursor) == expected
        assert int(predict_channel(mutated, channel)[row, col]) == expected
