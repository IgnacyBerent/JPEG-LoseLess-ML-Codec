from typing import cast

import numpy as np
import pytest

from jpg_compress.predictors.features import (
    ACTIVITY_FEATURE_NAME,
    BASE_FEATURE_NAMES,
    FEATURE_CONTRACT_VERSION,
    FEATURE_DTYPE,
    GRADIENT_FEATURE_NAMES,
    MED_FEATURE_NAME,
    PREVIOUS_CHANNEL_FEATURE_NAMES,
    SPATIAL_FEATURE_NAMES,
    TARGET_CONTRACT,
    VARIANCE_FEATURE_NAME,
    extract_feature_plane,
    extract_features,
    extract_target,
    extract_target_plane,
    feature_names,
    med_target,
)
from jpg_compress.predictors.loco_i import med_predict, predict_channel, predict_pixel
from jpg_compress.utils.pixels import (
    CHANNEL_B,
    CHANNEL_G,
    CHANNEL_R,
    STANDARD_OFFSETS,
    Cursor,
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


def _expected_stream_features(buffer: np.ndarray, cursor: Cursor) -> tuple[int, ...]:
    channel, row, col = cursor
    spatial = extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS)
    left, north, north_west, north_east, two_north, two_left = spatial
    gradient_ne = north_east - north
    gradient_nw = north - north_west
    gradient_w = north_west - left
    activity = abs(gradient_ne) + abs(gradient_nw) + abs(gradient_w)
    total = sum(spatial)
    total_squares = sum(value * value for value in spatial)
    variance = (len(spatial) * total_squares - total * total) // (len(spatial) * len(spatial))
    med_value = med_predict(left, north, north_west)
    previous = tuple(int(buffer[row, col, previous_channel]) for previous_channel in range(channel))
    return (
        left,
        north,
        north_west,
        north_east,
        two_north,
        two_left,
        gradient_ne,
        gradient_nw,
        gradient_w,
        activity,
        variance,
        med_value,
        *previous,
    )


def test_feature_contract_constants_and_names_are_stable() -> None:
    expected_dtype = np.dtype(np.int64)
    expected_base = (
        *SPATIAL_FEATURE_NAMES,
        *GRADIENT_FEATURE_NAMES,
        ACTIVITY_FEATURE_NAME,
        VARIANCE_FEATURE_NAME,
        MED_FEATURE_NAME,
    )
    assert FEATURE_CONTRACT_VERSION == "v1"
    assert TARGET_CONTRACT == "actual_pixel - MED_prediction"
    assert expected_dtype == FEATURE_DTYPE
    assert SPATIAL_FEATURE_NAMES == (
        "spatial_left",
        "spatial_north",
        "spatial_north_west",
        "spatial_north_east",
        "spatial_two_north",
        "spatial_two_left",
    )
    assert GRADIENT_FEATURE_NAMES == ("gradient_ne", "gradient_nw", "gradient_w")
    assert ACTIVITY_FEATURE_NAME == "activity"
    assert VARIANCE_FEATURE_NAME == "local_variance"
    assert MED_FEATURE_NAME == "med_prediction"
    assert PREVIOUS_CHANNEL_FEATURE_NAMES == ("prev_g", "prev_r")
    assert expected_base == BASE_FEATURE_NAMES
    assert feature_names(CHANNEL_G) == BASE_FEATURE_NAMES
    assert feature_names(CHANNEL_R) == (*BASE_FEATURE_NAMES, "prev_g")
    assert feature_names(CHANNEL_B) == (*BASE_FEATURE_NAMES, "prev_g", "prev_r")


@pytest.mark.parametrize("channel", [-1, 3], ids=["negative", "too-large"])
def test_feature_names_fails_for_invalid_channel(channel: int) -> None:
    with pytest.raises(ValueError, match="Channel index must be in \\[0, 3\\)"):
        feature_names(channel)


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
def test_extract_features_rejects_malformed_contract_inputs_fails(
    buffer: object,
    cursor: Cursor,
    bit_depth: int,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        extract_features(cast(np.ndarray, buffer), cursor, bit_depth=bit_depth)


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
def test_streaming_features_match_shared_families_and_channel_availability(
    channel: int,
) -> None:
    sentinel = 255
    cursor: Cursor = (channel, 2, 2)
    buffer = build_causal_buffer(
        height=4,
        width=4,
        cursor=cursor,
        seed=DEFAULT_SEED,
        sentinel=sentinel,
    )

    features = extract_features(buffer, cursor)

    assert features == _expected_stream_features(buffer, cursor)
    assert len(features) == len(feature_names(channel))
    assert all(isinstance(value, int) and not isinstance(value, bool) for value in features)
    assert sentinel not in features[: len(SPATIAL_FEATURE_NAMES)]
    previous_values = features[len(BASE_FEATURE_NAMES) :]
    assert previous_values == tuple(int(buffer[2, 2, previous]) for previous in range(channel))
    if channel == CHANNEL_G:
        assert previous_values == ()
    elif channel == CHANNEL_R:
        assert previous_values == (int(buffer[2, 2, CHANNEL_G]),)
    else:
        assert previous_values == (
            int(buffer[2, 2, CHANNEL_G]),
            int(buffer[2, 2, CHANNEL_R]),
        )


@pytest.mark.parametrize(
    ("actual", "predicted", "expected"),
    [(200, 128, 72), (10, 30, -20), (0, 0, 0)],
    ids=["positive", "negative", "zero"],
)
def test_med_target_returns_actual_minus_prediction_passes(
    actual: int,
    predicted: int,
    expected: int,
) -> None:
    target = med_target(actual, predicted)

    assert target == expected
    assert isinstance(target, int)
    assert not isinstance(target, bool)


def test_streaming_target_matches_actual_minus_med_prediction() -> None:
    sentinel = 255
    cursor: Cursor = (CHANNEL_R, 2, 2)
    buffer = build_causal_buffer(
        height=4,
        width=4,
        cursor=cursor,
        seed=DEFAULT_SEED,
        sentinel=sentinel,
    )
    actual = 17
    prediction = predict_pixel(buffer, cursor)

    target = extract_target(buffer, cursor, actual)

    assert target == actual - prediction
    assert isinstance(target, int)
    assert not isinstance(target, bool)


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
def test_batch_feature_extraction_matches_streaming_passes(
    channel: int,
    height: int,
    width: int,
    image_kind: str,
) -> None:
    buffer = _build_buffer(height, width, image_kind=image_kind)
    before = buffer.copy()

    plane = extract_feature_plane(buffer, channel)

    assert plane.dtype == FEATURE_DTYPE
    assert plane.shape == (height, width, len(feature_names(channel)))
    for cursor in iter_channel_traversal(height, width, channel):
        _, row, col = cursor
        assert tuple(int(value) for value in plane[row, col]) == extract_features(buffer, cursor)
    np.testing.assert_array_equal(buffer, before)


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
@pytest.mark.parametrize(
    ("height", "width", "image_kind"),
    [
        (3, 4, "random"),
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
def test_target_plane_matches_actual_minus_med_prediction_passes(
    channel: int,
    height: int,
    width: int,
    image_kind: str,
) -> None:
    buffer = _build_buffer(height, width, image_kind=image_kind)

    plane = extract_target_plane(buffer, channel)

    assert plane.dtype == np.int64
    assert plane.shape == (height, width)
    predictions = predict_channel(buffer, channel)
    np.testing.assert_array_equal(
        plane,
        buffer[..., channel].astype(np.int64) - predictions,
    )
    for cursor in iter_channel_traversal(height, width, channel):
        _, row, col = cursor
        actual = int(buffer[row, col, channel])
        assert int(plane[row, col]) == extract_target(buffer, cursor, actual)


def test_current_and_future_mutation_does_not_change_features_or_predictions() -> None:
    height, width = 3, 4
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    original_feature_planes = {
        channel: extract_feature_plane(buffer, channel) for channel in CHANNELS
    }
    original_prediction_planes = {channel: predict_channel(buffer, channel) for channel in CHANNELS}

    for cursor in iter_traversal(height, width):
        channel, row, col = cursor
        mutated = _with_mutated_non_causal(buffer, cursor)
        expected_features = tuple(
            int(value) for value in original_feature_planes[channel][row, col]
        )
        expected_prediction = int(original_prediction_planes[channel][row, col])

        assert tuple(int(value) for value in extract_feature_plane(mutated, channel)[row, col]) == (
            expected_features
        )
        assert extract_features(mutated, cursor) == expected_features
        assert predict_pixel(mutated, cursor) == expected_prediction
        assert int(predict_channel(mutated, channel)[row, col]) == expected_prediction


def test_feature_and_prediction_outputs_are_integer_typed() -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    cursor: Cursor = (CHANNEL_B, 2, 3)

    prediction = predict_pixel(buffer, cursor)
    features = extract_features(buffer, cursor)

    assert isinstance(prediction, int)
    assert not isinstance(prediction, bool)
    assert all(isinstance(value, int) and not isinstance(value, bool) for value in features)
    assert predict_channel(buffer, CHANNEL_B).dtype == np.int64
    assert extract_feature_plane(buffer, CHANNEL_B).dtype == np.int64
    assert extract_target_plane(buffer, CHANNEL_B).dtype == np.int64
