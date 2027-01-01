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
from tests.factories import DEFAULT_SEED, build_causal_buffer, build_image

CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)
CHANNEL_IDS = ("g", "r", "b")


def _build_buffer(height: int, width: int, *, image_kind: str) -> np.ndarray:
    image = build_image(height=height, width=width, seed=DEFAULT_SEED)
    if image_kind == "saturated":
        return np.where(image < 128, 0, 255).astype(np.uint8)
    return image


def _non_causal_mask(height: int, width: int, cursor: Cursor) -> np.ndarray:
    channel, row, col = cursor
    mask = np.zeros((height, width, 3), dtype=bool)
    for candidate_channel in range(3):
        for candidate_row in range(height):
            for candidate_col in range(width):
                is_causal = candidate_channel < channel or (
                    candidate_channel == channel
                    and (candidate_row < row or (candidate_row == row and candidate_col < col))
                )
                if not is_causal:
                    mask[candidate_row, candidate_col, candidate_channel] = True
    return mask


def _with_mutated_non_causal(buffer: np.ndarray, cursor: Cursor) -> np.ndarray:
    mutated = buffer.copy()
    mask = _non_causal_mask(buffer.shape[0], buffer.shape[1], cursor)
    mutated[mask] = np.bitwise_xor(mutated[mask], np.uint8(255))
    return mutated


def test_med_offsets_are_standard_causal_neighbors() -> None:
    assert MED_OFFSETS == (LEFT, NORTH, NORTH_WEST, NORTH_EAST)


@pytest.mark.parametrize(
    ("left", "north", "north_west", "expected"),
    [
        (100, 50, 150, 50),
        (100, 50, 100, 50),
        (50, 100, 150, 50),
        (100, 50, 20, 100),
        (100, 50, 50, 100),
        (50, 100, 20, 100),
        (100, 50, 70, 80),
        (40, 90, 70, 60),
        (-5, 10, 20, 0),
        (300, 200, 100, 255),
        (200, 300, 100, 255),
    ],
    ids=[
        "c-above-max",
        "c-equals-max",
        "c-above-max-reversed",
        "c-below-min",
        "c-equals-min",
        "c-below-min-reversed",
        "linear",
        "linear-reversed",
        "clamp-low",
        "clamp-high",
        "clamp-high-reversed",
    ],
)
def test_med_predict_cases_passes(
    left: int,
    north: int,
    north_west: int,
    expected: int,
) -> None:
    prediction = med_predict(left, north, north_west)

    assert prediction == expected
    assert isinstance(prediction, int)
    assert not isinstance(prediction, bool)


@pytest.mark.parametrize(
    ("actual", "predicted", "expected"),
    [(200, 120, 80), (10, 30, -20), (0, 0, 0)],
    ids=["positive", "negative", "zero"],
)
def test_residual_contract_returns_actual_minus_predicted_passes(
    actual: int,
    predicted: int,
    expected: int,
) -> None:
    assert residual(actual, predicted) == expected


@pytest.mark.parametrize(
    ("height", "width", "image_kind"),
    [
        (4, 5, "random"),
        (1, 1, "random"),
        (2, 2, "random"),
        (1, 5, "random"),
        (5, 1, "random"),
        (3, 4, "saturated"),
    ],
    ids=[
        "random",
        "tiny-1x1",
        "tiny-2x2",
        "single-row",
        "single-column",
        "edge-values",
    ],
)
def test_predict_pixel_matches_shared_med_neighborhood_passes(
    height: int,
    width: int,
    image_kind: str,
) -> None:
    buffer = _build_buffer(height, width, image_kind=image_kind)

    for cursor in iter_traversal(height, width):
        left, north, north_west, _north_east = extract_causal_neighborhood(
            buffer,
            cursor,
            MED_OFFSETS,
        )
        expected = med_predict(left, north, north_west)

        prediction = predict_pixel(buffer, cursor)

        assert prediction == expected
        assert 0 <= prediction <= 255


@pytest.mark.parametrize(
    "operation",
    [predict_pixel, LocoIPredictor().predict],
    ids=["predict-pixel", "loco-i-predictor-predict"],
)
@pytest.mark.parametrize(
    ("buffer", "cursor", "bit_depth", "error", "message"),
    [
        (
            [[[0, 0, 0]]],
            (CHANNEL_G, 0, 0),
            8,
            TypeError,
            r"must be a numpy\.ndarray",
        ),
        (
            build_image(height=2, width=2, seed=DEFAULT_SEED),
            (CHANNEL_G, 2, 0),
            8,
            ValueError,
            r"outside a 2x2 image",
        ),
        (
            build_image(height=2, width=2, seed=DEFAULT_SEED),
            (CHANNEL_G, 0, 0),
            16,
            ValueError,
            r"Unsupported bit depth: 16",
        ),
    ],
    ids=["buffer", "cursor", "bit-depth"],
)
def test_public_predictor_entry_points_reject_malformed_inputs_fails(
    operation: Callable[..., int],
    buffer: object,
    cursor: Cursor,
    bit_depth: int,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        operation(cast(np.ndarray, buffer), cursor, bit_depth=bit_depth)


def test_tiny_1x1_prediction_uses_boundary_fallback_midpoint() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    fallback = boundary_fallback(DEFAULT_BIT_DEPTH)
    assert fallback == 128

    for channel in CHANNELS:
        assert predict_pixel(buffer, (channel, 0, 0)) == fallback
        np.testing.assert_array_equal(
            predict_channel(buffer, channel),
            np.full((1, 1), fallback, dtype=np.int64),
        )


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
@pytest.mark.parametrize(
    ("height", "width", "image_kind"),
    [
        (4, 5, "random"),
        (1, 1, "random"),
        (2, 2, "random"),
        (1, 5, "random"),
        (5, 1, "random"),
        (3, 4, "saturated"),
    ],
    ids=[
        "random",
        "tiny-1x1",
        "tiny-2x2",
        "single-row",
        "single-column",
        "edge-values",
    ],
)
def test_batch_prediction_matches_streaming_passes(
    channel: int,
    height: int,
    width: int,
    image_kind: str,
) -> None:
    buffer = _build_buffer(height, width, image_kind=image_kind)
    before = buffer.copy()

    plane = predict_channel(buffer, channel)

    assert plane.dtype == np.int64
    assert plane.shape == (height, width)
    for cursor in iter_channel_traversal(height, width, channel):
        _, row, col = cursor
        assert int(plane[row, col]) == predict_pixel(buffer, cursor)
    np.testing.assert_array_equal(buffer, before)


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
def test_sentinel_current_and_future_values_never_enter_predictions(
    channel: int,
) -> None:
    sentinel = 255
    cursor: Cursor = (channel, 2, 3)
    buffer = build_causal_buffer(
        height=4,
        width=5,
        cursor=cursor,
        seed=DEFAULT_SEED,
        sentinel=sentinel,
    )
    neighbors = extract_causal_neighborhood(buffer, cursor, MED_OFFSETS)
    left, north, north_west, _north_east = neighbors

    prediction = predict_pixel(buffer, cursor)

    assert sentinel not in neighbors
    assert left != sentinel
    assert north != sentinel
    assert north_west != sentinel
    assert prediction == med_predict(left, north, north_west)
    mutated = _with_mutated_non_causal(buffer, cursor)
    assert predict_pixel(mutated, cursor) == prediction
    assert int(predict_channel(mutated, channel)[2, 3]) == prediction


def test_future_mutation_does_not_change_earlier_prediction_outputs() -> None:
    height, width = 2, 3
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    original_planes = {channel: predict_channel(buffer, channel) for channel in CHANNELS}

    for cursor in iter_traversal(height, width):
        channel, row, col = cursor
        mutated = _with_mutated_non_causal(buffer, cursor)
        expected = int(original_planes[channel][row, col])

        assert predict_pixel(mutated, cursor) == expected
        assert int(predict_channel(mutated, channel)[row, col]) == expected
