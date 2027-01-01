import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.predictors import LOCO_I_ID, Predictor
from jpg_compress.predictors.loco_i import LocoIPredictor
from jpg_compress.utils.fixedpoint import finalize_prediction
from jpg_compress.utils.pixels import (
    CHANNEL_B,
    CHANNEL_G,
    CHANNEL_R,
    DEFAULT_BIT_DEPTH,
    LEFT,
    NORTH,
    Cursor,
    extract_causal_neighborhood,
    extract_causal_plane,
    iter_channel_traversal,
)
from tests.factories import (
    DEFAULT_SEED,
    build_causal_buffer,
    build_image,
    build_sample_image,
    mutate_non_causal,
)

CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)


class StubPredictor:
    """Test double implementing the injected Predictor protocol."""

    predictor_id = "stub_test"

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        left, north = extract_causal_neighborhood(
            buffer, cursor, (LEFT, NORTH), bit_depth=bit_depth
        )
        return finalize_prediction(left + north - 128, bit_depth=bit_depth)

    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        neighborhood = extract_causal_plane(buffer, channel, (LEFT, NORTH), bit_depth=bit_depth)
        raw = neighborhood[..., 0] + neighborhood[..., 1] - 128
        return finalize_prediction(raw, bit_depth=bit_depth)


def _build_predictor(predictor_kind: str) -> Predictor:
    if predictor_kind == "med":
        return LocoIPredictor()
    if predictor_kind == "stub":
        return StubPredictor()
    raise AssertionError(f"Unknown predictor kind: {predictor_kind}")


def test_med_predictor_exposes_stable_loco_i_protocol_id_passes() -> None:
    predictor = LocoIPredictor()
    assert isinstance(predictor, Predictor)
    assert predictor.predictor_id == LOCO_I_ID
    assert predictor.predictor_id == "loco_i"


@pytest.mark.parametrize("predictor_kind", ["med", "stub"], ids=["med", "stub"])
def test_protocol_batch_prediction_matches_streaming_for_med_and_stub_passes(
    predictor_kind: str,
) -> None:
    predictor = _build_predictor(predictor_kind)
    for height, width, image_kind in ((2, 3, "random"), (1, 1, "random")):
        buffer = build_sample_image(height, width, kind=image_kind, seed=DEFAULT_SEED)
        before = buffer.copy()
        for channel in CHANNELS:
            plane = predictor.predict_channel(buffer, channel)
            assert plane.dtype == np.int64
            assert plane.shape == (height, width)
            for cursor in iter_channel_traversal(height, width, channel):
                _, row, col = cursor
                prediction = predictor.predict(buffer, cursor)
                assert isinstance(prediction, int)
                assert not isinstance(prediction, bool)
                assert 0 <= prediction <= 255
                assert int(plane[row, col]) == prediction
        np.testing.assert_array_equal(buffer, before)


@pytest.mark.parametrize("predictor_kind", ["med", "stub"], ids=["med", "stub"])
def test_protocol_predictions_ignore_non_causal_sentinels_passes(
    predictor_kind: str,
) -> None:
    predictor = _build_predictor(predictor_kind)
    for channel in CHANNELS:
        sentinel = 255
        cursor: Cursor = (channel, 2, 3)
        buffer = build_causal_buffer(
            height=4, width=5, cursor=cursor, seed=DEFAULT_SEED, sentinel=sentinel
        )
        mutated = mutate_non_causal(buffer, cursor)
        prediction = predictor.predict(buffer, cursor)
        assert predictor.predict(mutated, cursor) == prediction
        assert int(predictor.predict_channel(mutated, channel)[2, 3]) == prediction
        assert 0 <= prediction <= 255


def test_protocol_implementations_perform_no_io_or_buffer_mutation_passes(
    mocker: MockerFixture,
) -> None:
    mocker.patch("builtins.open", side_effect=AssertionError("unexpected file I/O"))
    buffer = build_image(height=4, width=5, seed=DEFAULT_SEED)
    before = buffer.copy()
    for predictor in (LocoIPredictor(), StubPredictor()):
        for channel in CHANNELS:
            plane = predictor.predict_channel(buffer, channel)
            assert not np.shares_memory(plane, buffer)
            for cursor in iter_channel_traversal(4, 5, channel):
                assert 0 <= predictor.predict(buffer, cursor) <= 255
    np.testing.assert_array_equal(buffer, before)
