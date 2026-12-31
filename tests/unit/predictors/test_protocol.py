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
from tests.factories import DEFAULT_SEED, build_causal_buffer, build_image

CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)
CHANNEL_IDS = ("g", "r", "b")


class StubPredictor:
    """Test double implementing the injected Predictor protocol."""

    predictor_id = "stub_test"

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, Cursor, int]] = []

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        self.calls.append((buffer, cursor, bit_depth))
        left, north = extract_causal_neighborhood(
            buffer,
            cursor,
            (LEFT, NORTH),
            bit_depth=bit_depth,
        )
        return finalize_prediction(left + north - 128, bit_depth=bit_depth)

    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        neighborhood = extract_causal_plane(
            buffer,
            channel,
            (LEFT, NORTH),
            bit_depth=bit_depth,
        )
        raw = neighborhood[..., 0] + neighborhood[..., 1] - 128
        return finalize_prediction(raw, bit_depth=bit_depth)


def _build_buffer(height: int, width: int, *, image_kind: str) -> np.ndarray:
    image = build_image(height=height, width=width, seed=DEFAULT_SEED)
    if image_kind == "saturated":
        return np.where(image < 128, 0, 255).astype(np.uint8)
    return image


def _build_predictor(predictor_kind: str) -> Predictor:
    if predictor_kind == "med":
        return LocoIPredictor()
    if predictor_kind == "stub":
        return StubPredictor()
    raise AssertionError(f"Unknown predictor kind: {predictor_kind}")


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


def test_med_predictor_exposes_stable_loco_i_protocol_id() -> None:
    predictor = LocoIPredictor()

    assert isinstance(predictor, Predictor)
    assert predictor.predictor_id == LOCO_I_ID
    assert predictor.predictor_id == "loco_i"


def test_stub_predictor_receives_canonical_buffer_and_cursor_passes() -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    before = buffer.copy()
    stub = StubPredictor()
    assert isinstance(stub, Predictor)
    cursor: Cursor = (CHANNEL_G, 2, 3)
    predictor: Predictor = stub

    prediction = predictor.predict(buffer, cursor, bit_depth=8)

    assert isinstance(prediction, int)
    assert not isinstance(prediction, bool)
    assert 0 <= prediction <= 255
    assert len(stub.calls) == 1
    received_buffer, received_cursor, received_bit_depth = stub.calls[0]
    assert received_buffer is buffer
    assert received_cursor == cursor
    assert received_bit_depth == 8
    left, north = extract_causal_neighborhood(buffer, cursor, (LEFT, NORTH))
    assert prediction == finalize_prediction(left + north - 128, bit_depth=8)
    np.testing.assert_array_equal(buffer, before)


def test_stub_predictor_clamps_out_of_range_predictions_passes() -> None:
    buffer = _build_buffer(3, 4, image_kind="saturated")
    stub = StubPredictor()

    plane = stub.predict_channel(buffer, CHANNEL_G, bit_depth=8)

    assert plane.dtype == np.int64
    assert plane.shape == (3, 4)
    assert int(plane.min()) == 0
    assert int(plane.max()) == 255
    for row in range(3):
        for col in range(4):
            cursor: Cursor = (CHANNEL_G, row, col)
            assert int(plane[row, col]) == stub.predict(buffer, cursor, bit_depth=8)


@pytest.mark.parametrize("predictor_kind", ["med", "stub"], ids=["med", "stub"])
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
def test_protocol_batch_prediction_matches_streaming_passes(
    predictor_kind: str,
    height: int,
    width: int,
    image_kind: str,
) -> None:
    buffer = _build_buffer(height, width, image_kind=image_kind)
    before = buffer.copy()
    predictor = _build_predictor(predictor_kind)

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
@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
def test_protocol_predictions_ignore_non_causal_sentinels(
    predictor_kind: str,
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
    mutated = _with_mutated_non_causal(buffer, cursor)
    predictor = _build_predictor(predictor_kind)

    prediction = predictor.predict(buffer, cursor)
    mutated_prediction = predictor.predict(mutated, cursor)
    plane_prediction = int(predictor.predict_channel(mutated, channel)[2, 3])

    assert mutated_prediction == prediction
    assert plane_prediction == prediction
    assert 0 <= prediction <= 255


def test_protocol_implementations_perform_no_io_or_buffer_mutation(
    mocker: MockerFixture,
) -> None:
    mocker.patch("builtins.open", side_effect=AssertionError("unexpected file I/O"))
    buffer = build_image(height=4, width=5, seed=DEFAULT_SEED)
    before = buffer.copy()
    predictors: tuple[Predictor, ...] = (LocoIPredictor(), StubPredictor())

    for predictor in predictors:
        for channel in CHANNELS:
            plane = predictor.predict_channel(buffer, channel)
            assert not np.shares_memory(plane, buffer)
            for cursor in iter_channel_traversal(4, 5, channel):
                prediction = predictor.predict(buffer, cursor)
                assert 0 <= prediction <= 255

    np.testing.assert_array_equal(buffer, before)
