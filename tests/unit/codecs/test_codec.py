import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.utils.pixels import Cursor, iter_traversal
from tests.factories import DEFAULT_SEED, build_image


class _StubPredictor:
    def __init__(
        self,
        prediction: int = 0,
        *,
        events: list[tuple[object, ...]] | None = None,
    ) -> None:
        self._prediction = prediction
        self._events = events if events is not None else []
        self.predict_calls: list[tuple[Cursor, np.ndarray]] = []

    @property
    def predictor_id(self) -> str:
        return "stub"

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = 8,
    ) -> int:
        assert bit_depth == 8
        self._events.append(("predict", cursor))
        self.predict_calls.append((cursor, buffer.copy()))
        return self._prediction

    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = 8,
    ) -> np.ndarray:
        raise AssertionError(
            f"codec must use streaming predict, not predict_channel: "
            f"{buffer.shape} channel={channel} bit_depth={bit_depth}"
        )


class _StubEntropy:
    def __init__(
        self,
        *,
        events: list[tuple[object, ...]] | None = None,
        decode_residuals: list[int] | None = None,
        payload: bytes = b"payload",
        coder_metadata: bytes = b"coder-metadata",
    ) -> None:
        self._events = events if events is not None else []
        self._decode_residuals = list(decode_residuals or [])
        self._payload = payload
        self._coder_metadata = coder_metadata
        self.encoded_residuals: list[int] = []
        self.encode_calls: list[tuple[int, Cursor, np.ndarray]] = []
        self.decode_calls: list[tuple[int, Cursor, np.ndarray]] = []
        self.start_decoder_calls: list[tuple[bytes, bytes]] = []
        self.finished = False
        self.metadata_exported = False

    def begin_encoder(self) -> None:
        self._events.append(("begin_encoder",))
        self.encoded_residuals = []

    def encode_residual(
        self,
        residual: int,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> None:
        cursor = (channel, row, col)
        self._events.append(("encode_residual", cursor))
        self.encoded_residuals.append(residual)
        self.encode_calls.append((residual, cursor, reconstructed_image.copy()))

    def finish(self) -> bytes:
        self._events.append(("finish",))
        self.finished = True
        return self._payload

    def export_coder_metadata(self) -> bytes:
        assert self.finished
        self._events.append(("export_coder_metadata",))
        self.metadata_exported = True
        return self._coder_metadata

    def start_decoder(self, payload: bytes, coder_metadata: bytes) -> None:
        self._events.append(("start_decoder", payload, coder_metadata))
        self.start_decoder_calls.append((payload, coder_metadata))

    def decode_residual(
        self,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> int:
        cursor = (channel, row, col)
        self._events.append(("decode_residual", cursor))
        residual = self._decode_residuals.pop(0)
        self.decode_calls.append((residual, cursor, reconstructed_image.copy()))
        return residual


def _expected_buffer_snapshots(
    image: np.ndarray,
    cursors: list[Cursor],
) -> list[np.ndarray]:
    current = np.zeros_like(image)
    snapshots: list[np.ndarray] = []
    for channel, row, col in cursors:
        snapshots.append(current.copy())
        current[row, col, channel] = image[row, col, channel]
    return snapshots


def _assert_events_alternate(
    events: list[tuple[object, ...]],
    first_event: tuple[object, ...],
    predictor_event: str,
    entropy_event: str,
    cursors: list[Cursor],
) -> None:
    assert events[0] == first_event
    body = events[1 : 1 + 2 * len(cursors)]
    assert len(body) == 2 * len(cursors)
    for index, cursor in enumerate(cursors):
        assert body[2 * index] == (predictor_event, cursor)
        assert body[2 * index + 1] == (entropy_event, cursor)


def test_encode_traverses_causally_calls_prediction_before_residual_and_roundtrips_passes() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    cursors = list(iter_traversal(2, 3))
    events: list[tuple[object, ...]] = []
    predictor = _StubPredictor(7, events=events)
    entropy = _StubEntropy(events=events)
    codec = Codec(predictor, entropy)

    encoded = codec.encode(image)

    assert isinstance(encoded, EncodedPayload)
    assert encoded.payload == b"payload"
    assert encoded.coder_metadata == b"coder-metadata"
    assert [cursor for cursor, _ in predictor.predict_calls] == cursors
    assert [cursor for _, cursor, _ in entropy.encode_calls] == cursors
    _assert_events_alternate(
        events,
        ("begin_encoder",),
        "predict",
        "encode_residual",
        cursors,
    )
    assert events[-2:] == [("finish",), ("export_coder_metadata",)]
    snapshots = _expected_buffer_snapshots(image, cursors)
    for (cursor, predictor_snapshot), (residual, entropy_cursor, entropy_snapshot), expected in zip(
        predictor.predict_calls,
        entropy.encode_calls,
        snapshots,
        strict=True,
    ):
        assert entropy_cursor == cursor
        np.testing.assert_array_equal(predictor_snapshot, expected)
        np.testing.assert_array_equal(entropy_snapshot, expected)
        actual = int(image[cursor[1], cursor[2], cursor[0]])
        assert residual == actual - 7

    decoder_entropy = _StubEntropy(decode_residuals=entropy.encoded_residuals)
    decoder = Codec(_StubPredictor(7), decoder_entropy)
    decoded = decoder.decode(encoded.payload, encoded.coder_metadata, 2, 3)

    np.testing.assert_array_equal(decoded, image)


def test_decode_traverses_causally_and_reconstructs_predicted_plus_residual_passes() -> None:
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    cursors = list(iter_traversal(2, 2))
    prediction = 13
    residuals = [int(image[row, col, channel]) - prediction for channel, row, col in cursors]
    events: list[tuple[object, ...]] = []
    predictor = _StubPredictor(prediction, events=events)
    entropy = _StubEntropy(events=events, decode_residuals=residuals)
    codec = Codec(predictor, entropy)

    decoded = codec.decode(b"wire-payload", b"wire-metadata", 2, 2)

    assert entropy.start_decoder_calls == [(b"wire-payload", b"wire-metadata")]
    assert [cursor for cursor, _ in predictor.predict_calls] == cursors
    assert [cursor for _, cursor, _ in entropy.decode_calls] == cursors
    _assert_events_alternate(
        events,
        ("start_decoder", b"wire-payload", b"wire-metadata"),
        "predict",
        "decode_residual",
        cursors,
    )
    snapshots = _expected_buffer_snapshots(image, cursors)
    for (cursor, predictor_snapshot), (residual, entropy_cursor, entropy_snapshot), expected in zip(
        predictor.predict_calls,
        entropy.decode_calls,
        snapshots,
        strict=True,
    ):
        assert entropy_cursor == cursor
        np.testing.assert_array_equal(predictor_snapshot, expected)
        np.testing.assert_array_equal(entropy_snapshot, expected)
        actual = int(image[cursor[1], cursor[2], cursor[0]])
        assert prediction + residual == actual
    np.testing.assert_array_equal(decoded, image)


def test_decode_accepts_boundary_sample_range_passes() -> None:
    events: list[tuple[object, ...]] = []
    predictor = _StubPredictor(1, events=events)
    entropy = _StubEntropy(events=events, decode_residuals=[-1, 254, 0])
    codec = Codec(predictor, entropy)

    decoded = codec.decode(b"payload", b"metadata", 1, 1)

    assert decoded[0, 0, 0] == 0
    assert decoded[0, 0, 1] == 255
    assert decoded[0, 0, 2] == 1


def test_encode_and_decode_never_expose_current_future_or_later_channel_values_passes() -> None:
    sentinel = 255
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    image[...] = sentinel
    cursors = list(iter_traversal(2, 2))
    snapshots = _expected_buffer_snapshots(image, cursors)

    encode_events: list[tuple[object, ...]] = []
    encode_predictor = _StubPredictor(0, events=encode_events)
    encode_entropy = _StubEntropy(events=encode_events)
    Codec(encode_predictor, encode_entropy).encode(image)

    for (_, predictor_snapshot), (residual, _, entropy_snapshot), expected in zip(
        encode_predictor.predict_calls,
        encode_entropy.encode_calls,
        snapshots,
        strict=True,
    ):
        np.testing.assert_array_equal(predictor_snapshot, expected)
        np.testing.assert_array_equal(entropy_snapshot, expected)
        assert residual == sentinel
    assert encode_entropy.encoded_residuals == [sentinel] * len(cursors)

    decode_events: list[tuple[object, ...]] = []
    decode_predictor = _StubPredictor(0, events=decode_events)
    decode_entropy = _StubEntropy(
        events=decode_events,
        decode_residuals=[sentinel] * len(cursors),
    )
    decoded = Codec(decode_predictor, decode_entropy).decode(
        b"payload",
        b"metadata",
        2,
        2,
    )

    for (_, predictor_snapshot), (_, _, entropy_snapshot), expected in zip(
        decode_predictor.predict_calls,
        decode_entropy.decode_calls,
        snapshots,
        strict=True,
    ):
        np.testing.assert_array_equal(predictor_snapshot, expected)
        np.testing.assert_array_equal(entropy_snapshot, expected)
    assert np.all(decoded == sentinel)


@pytest.mark.parametrize(
    ("prediction", "residual", "actual"),
    [
        (10, -11, -1),
        (10, 246, 256),
    ],
    ids=["below-zero", "above-max"],
)
def test_decode_rejects_reconstructed_sample_outside_range_fails(
    prediction: int,
    residual: int,
    actual: int,
) -> None:
    predictor = _StubPredictor(prediction)
    entropy = _StubEntropy(decode_residuals=[residual, 0, 0])
    codec = Codec(predictor, entropy)

    with pytest.raises(
        ValueError,
        match=(
            rf"Decoded sample out of range at \(channel=0, row=0, col=0\): "
            rf"{actual} is not in \[0, 255\]"
        ),
    ):
        codec.decode(b"payload", b"metadata", 1, 1)


@pytest.mark.parametrize("bit_depth", [0, 16], ids=["zero", "sixteen"])
def test_codec_rejects_unsupported_bit_depth_fails(bit_depth: int) -> None:
    with pytest.raises(ValueError, match=f"Unsupported bit depth: {bit_depth}"):
        Codec(_StubPredictor(), _StubEntropy(), bit_depth=bit_depth)


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        ([[[0, 0, 0]]], TypeError, r"must be a numpy\.ndarray"),
        (np.zeros((2, 2), dtype=np.uint8), ValueError, "must have shape"),
        (np.zeros((2, 2, 2), dtype=np.uint8), ValueError, "must have 3 channels"),
        (np.empty((0, 2, 3), dtype=np.uint8), ValueError, "dimensions must be positive"),
        (np.zeros((2, 2, 3), dtype=np.int16), ValueError, "must have dtype uint8"),
    ],
    ids=["not-array", "two-dimensional", "wrong-channels", "zero-height", "wrong-dtype"],
)
def test_encode_rejects_malformed_image_before_starting_encoder_fails(
    image: object,
    error: type[Exception],
    message: str,
) -> None:
    events: list[tuple[object, ...]] = []
    codec = Codec(_StubPredictor(events=events), _StubEntropy(events=events))

    with pytest.raises(error, match=message):
        codec.encode(cast(np.ndarray, image))

    assert events == []


@pytest.mark.parametrize(
    ("height", "width"),
    [(0, 2), (2, 0), (-1, 2)],
    ids=["zero-height", "zero-width", "negative-height"],
)
def test_decode_rejects_non_positive_dimensions_fails(height: int, width: int) -> None:
    codec = Codec(_StubPredictor(), _StubEntropy())

    with pytest.raises(ValueError, match="Image dimensions must be positive"):
        codec.decode(b"payload", b"metadata", height, width)


class _CallbackEntropy(_StubEntropy):
    def __init__(self, on_begin_encoder: Callable[[], None]) -> None:
        super().__init__()
        self._on_begin_encoder = on_begin_encoder

    def begin_encoder(self) -> None:
        self._on_begin_encoder()
        super().begin_encoder()


class _BlockingPredictor(_StubPredictor):
    def __init__(self, entered: threading.Event, release: threading.Event) -> None:
        super().__init__()
        self._entered = entered
        self._release = release
        self._blocked = False

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = 8,
    ) -> int:
        if not self._blocked:
            self._blocked = True
            self._entered.set()
            assert self._release.wait(timeout=5)
        return super().predict(buffer, cursor, bit_depth=bit_depth)


class _FailOnceEntropy(_StubEntropy):
    def __init__(self, *, decode_residuals: list[int] | None = None) -> None:
        super().__init__(decode_residuals=decode_residuals)
        self.fail_encode = True
        self.fail_decode = True

    def encode_residual(
        self,
        residual: int,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> None:
        if self.fail_encode:
            self.fail_encode = False
            raise ValueError("encode failure")
        super().encode_residual(residual, reconstructed_image, channel, row, col)

    def start_decoder(self, payload: bytes, coder_metadata: bytes) -> None:
        if self.fail_decode:
            self.fail_decode = False
            raise ValueError("decode failure")
        super().start_decoder(payload, coder_metadata)


def test_codec_rejects_reentrant_encode_and_reset_while_stream_active_fails() -> None:
    image = build_image(height=1, width=1, seed=DEFAULT_SEED)
    codec_ref: list[Codec] = []
    reentrant_errors: list[RuntimeError] = []
    reset_errors: list[RuntimeError] = []
    attempted = False

    def attempt_reentrant_use() -> None:
        nonlocal attempted
        if attempted:
            return
        attempted = True
        codec = codec_ref[0]
        with pytest.raises(RuntimeError, match="already processing a stream") as encode_info:
            codec.encode(image)
        reentrant_errors.append(encode_info.value)
        with pytest.raises(RuntimeError, match="reset requires an idle codec") as reset_info:
            codec.reset()
        reset_errors.append(reset_info.value)

    codec = Codec(_StubPredictor(), _CallbackEntropy(attempt_reentrant_use))
    codec_ref.append(codec)

    encoded = codec.encode(image)
    reused = codec.encode(image)

    assert len(reentrant_errors) == 1
    assert len(reset_errors) == 1
    assert reused == encoded
    assert encoded == EncodedPayload(payload=b"payload", coder_metadata=b"coder-metadata")


def test_codec_rejects_concurrent_stream_use_and_recovers_passes() -> None:
    image = build_image(height=1, width=2, seed=DEFAULT_SEED)
    entered = threading.Event()
    release = threading.Event()
    codec = Codec(_BlockingPredictor(entered, release), _StubEntropy())
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(codec.encode, image)
        assert entered.wait(timeout=5)
        with pytest.raises(RuntimeError, match="already processing a stream"):
            codec.encode(image)
        release.set()
        encoded = future.result(timeout=5)
    finally:
        release.set()
        pool.shutdown(wait=True)

    assert codec.encode(image) == encoded


def test_codec_recovers_after_failed_encode_and_decode_streams_passes() -> None:
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    entropy = _FailOnceEntropy()
    codec = Codec(_StubPredictor(0), entropy)

    with pytest.raises(ValueError, match="encode failure"):
        codec.encode(image)
    encoded = codec.encode(image)
    fresh_encoded = Codec(_StubPredictor(0), _StubEntropy()).encode(image)

    assert encoded == fresh_encoded
    decode_entropy = _FailOnceEntropy(decode_residuals=entropy.encoded_residuals)
    decode_codec = Codec(_StubPredictor(0), decode_entropy)
    with pytest.raises(ValueError, match="decode failure"):
        decode_codec.decode(encoded.payload, encoded.coder_metadata, 2, 2)
    decoded = decode_codec.decode(encoded.payload, encoded.coder_metadata, 2, 2)

    np.testing.assert_array_equal(decoded, image)


def test_codec_with_injected_stubs_performs_no_io_or_concrete_construction_passes(
    mocker: MockerFixture,
) -> None:
    for target in (
        "builtins.open",
        "pathlib.Path.open",
        "pathlib.Path.read_bytes",
        "pathlib.Path.write_bytes",
        "subprocess.run",
        "subprocess.Popen",
        "jpg_compress.predictors.loco_i.LocoIPredictor",
        "jpg_compress.entropy.golomb_rice.GolombRiceBackend",
        "jpg_compress.entropy.mappers.ZigzagMapper",
        "jpg_compress.entropy.mappers.HybridTokenMapper",
        "jpg_compress.entropy.context.ContextModel",
        "jpg_compress.entropy.facade.EntropyCoderFacade",
    ):
        mocker.patch(target, side_effect=AssertionError(f"unexpected access to {target}"))
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    events: list[tuple[object, ...]] = []
    predictor = _StubPredictor(9, events=events)
    entropy = _StubEntropy(events=events)
    codec = Codec(predictor, entropy)

    encoded = codec.encode(image)
    decoder_entropy = _StubEntropy(decode_residuals=entropy.encoded_residuals)
    decoder = Codec(_StubPredictor(9), decoder_entropy)
    decoded = decoder.decode(encoded.payload, encoded.coder_metadata, 2, 2)

    np.testing.assert_array_equal(decoded, image)
