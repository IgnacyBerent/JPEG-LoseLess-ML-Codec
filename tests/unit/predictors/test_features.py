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
from jpg_compress.predictors.loco_i import predict_channel, predict_pixel
from jpg_compress.utils.pixels import (
    CHANNEL_B,
    CHANNEL_G,
    CHANNEL_R,
    Cursor,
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
GOLDEN_VECTORS = {
    CHANNEL_G: (209, 214, 200, 94, 21, 199, -120, 14, -9, 143, 5337, 214),
    CHANNEL_R: (139, 114, 130, 46, 177, 164, -68, -16, -9, 93, 1790, 123, 114),
    CHANNEL_B: (113, 127, 32, 236, 51, 102, 109, 95, -81, 285, 4300, 127, 114, 57),
}


@pytest.mark.parametrize("channel", CHANNELS, ids=["g", "r", "b"])
def test_feature_contract_constants_names_and_golden_streaming_vectors_passes(
    channel: int,
) -> None:
    expected_base = (
        *SPATIAL_FEATURE_NAMES,
        *GRADIENT_FEATURE_NAMES,
        ACTIVITY_FEATURE_NAME,
        VARIANCE_FEATURE_NAME,
        MED_FEATURE_NAME,
    )
    assert FEATURE_CONTRACT_VERSION == "v1"
    assert TARGET_CONTRACT == "actual_pixel - MED_prediction"
    assert np.dtype(np.int64) == FEATURE_DTYPE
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

    cursor: Cursor = (channel, 2, 2)
    buffer = build_causal_buffer(height=4, width=4, cursor=cursor, seed=DEFAULT_SEED, sentinel=255)
    features = extract_features(buffer, cursor)
    assert features == GOLDEN_VECTORS[channel]
    assert len(features) == len(feature_names(channel))
    assert all(isinstance(value, int) and not isinstance(value, bool) for value in features)
    previous = tuple(int(buffer[2, 2, previous_channel]) for previous_channel in range(channel))
    assert features[len(BASE_FEATURE_NAMES) :] == previous


@pytest.mark.parametrize(
    ("height", "width", "image_kind"),
    [(3, 4, "random"), (1, 1, "random")],
    ids=["random", "tiny-1x1"],
)
def test_feature_and_target_planes_match_streaming_and_ignore_non_causal_values_passes(
    height: int, width: int, image_kind: str
) -> None:
    buffer = build_sample_image(height, width, kind=image_kind, seed=DEFAULT_SEED)
    before = buffer.copy()
    for channel in CHANNELS:
        plane = extract_feature_plane(buffer, channel)
        assert plane.dtype == FEATURE_DTYPE
        assert plane.shape == (height, width, len(feature_names(channel)))
        for cursor in iter_channel_traversal(height, width, channel):
            _, row, col = cursor
            assert tuple(int(value) for value in plane[row, col]) == extract_features(
                buffer, cursor
            )
        target_plane = extract_target_plane(buffer, channel)
        assert target_plane.dtype == np.int64
        assert target_plane.shape == (height, width)
        predictions = predict_channel(buffer, channel)
        np.testing.assert_array_equal(
            target_plane, buffer[..., channel].astype(np.int64) - predictions
        )
        for cursor in iter_channel_traversal(height, width, channel):
            _, row, col = cursor
            actual = int(buffer[row, col, channel])
            assert int(target_plane[row, col]) == extract_target(buffer, cursor, actual)
    np.testing.assert_array_equal(buffer, before)
    assert med_target(200, 128) == 72
    assert med_target(10, 30) == -20
    assert med_target(0, 0) == 0

    original_features = {channel: extract_feature_plane(buffer, channel) for channel in CHANNELS}
    original_predictions = {channel: predict_channel(buffer, channel) for channel in CHANNELS}
    for cursor in iter_traversal(height, width):
        channel, row, col = cursor
        mutated = mutate_non_causal(buffer, cursor)
        expected_features = tuple(int(v) for v in original_features[channel][row, col])
        expected_prediction = int(original_predictions[channel][row, col])
        assert (
            tuple(int(value) for value in extract_feature_plane(mutated, channel)[row, col])
            == expected_features
        )
        assert extract_features(mutated, cursor) == expected_features
        assert predict_pixel(mutated, cursor) == expected_prediction
        assert int(predict_channel(mutated, channel)[row, col]) == expected_prediction


def test_feature_contract_rejects_invalid_channels_and_inputs_fails() -> None:
    for channel in (-1, 3):
        with pytest.raises(ValueError, match=r"Channel index must be in \[0, 3\)"):
            feature_names(channel)
        with pytest.raises(ValueError, match=r"Channel index must be in \[0, 3\)"):
            extract_feature_plane(build_image(height=2, width=2, seed=DEFAULT_SEED), channel)
    buffer = build_image(height=2, width=2, seed=DEFAULT_SEED)
    for malformed, cursor, bit_depth, error, message in (
        ([[[0, 0, 0]]], (CHANNEL_G, 0, 0), 8, TypeError, r"must be a numpy\.ndarray"),
        (buffer, (CHANNEL_G, 2, 0), 8, ValueError, r"outside a 2x2 image"),
        (buffer, (CHANNEL_G, 0, 0), 16, ValueError, r"Unsupported bit depth: 16"),
    ):
        with pytest.raises(error, match=message):
            extract_features(cast(np.ndarray, malformed), cursor, bit_depth=bit_depth)
