import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import cast

import numpy as np
import numpy.testing
import pytest
from pytest_mock import MockerFixture

from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.entropy import PublicEntropyCoderAdapter, TrustedEntropyCoder
from jpg_compress.predictors import PublicPredictorAdapter, TrustedPredictor
from jpg_compress.utils.pixels import Cursor, iter_traversal
from tests.factories import DEFAULT_SEED, build_image


class _StubPredictor:
    def __init__(self, prediction: int = 0, *, events: list[str] | None = None) -> None:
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
        self._events.append("predict")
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
        decode_residuals: list[int] | None = None,
        payload: bytes = b"payload",
        coder_metadata: bytes = b"coder-metadata",
        events: list[str] | None = None,
    ) -> None:
        self._decode_residuals = list(decode_residuals or [])
        self._payload = payload
        self._coder_metadata = coder_metadata
        self._events = events if events is not None else []
        self.encoded_residuals: list[int] = []
        self.encode_calls: list[tuple[int, Cursor, np.ndarray]] = []
        self.decode_calls: list[tuple[int, Cursor, np.ndarray]] = []
        self.start_decoder_calls: list[tuple[bytes, bytes]] = []
        self.began = False
        self.started = False
        self.finished = False
        self.metadata_exported = False

    def begin_encoder(self) -> None:
        self.began = True
        self._events.append("begin_encoder")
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
        self._events.append("encode_residual")
        self.encoded_residuals.append(residual)
        self.encode_calls.append((residual, cursor, reconstructed_image.copy()))

    def finish(self) -> bytes:
        self.finished = True
        self._events.append("finish")
        return self._payload

    def export_coder_metadata(self) -> bytes:
        assert self.finished
        self.metadata_exported = True
        self._events.append("export_coder_metadata")
        return self._coder_metadata

    def start_decoder(self, payload: bytes, coder_metadata: bytes) -> None:
        self.started = True
        self._events.append("start_decoder")
        self.start_decoder_calls.append((payload, coder_metadata))

    def decode_residual(
        self,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> int:
        cursor = (channel, row, col)
        residual = self._decode_residuals.pop(0)
        self._events.append("decode_residual")
        self.decode_calls.append((residual, cursor, reconstructed_image.copy()))
        return residual


class _ChannelStubPredictor(_StubPredictor):
    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = 8,
    ) -> np.ndarray:
        assert channel == 0
        assert bit_depth == 8
        self._events.append("predict_channel")
        return np.full(buffer.shape[:2], self._prediction, dtype=np.int64)


def _expected_buffer_snapshots(image: np.ndarray, cursors: list[Cursor]) -> list[np.ndarray]:
    current = np.zeros_like(image)
    snapshots: list[np.ndarray] = []
    for channel, row, col in cursors:
        snapshots.append(current.copy())
        current[row, col, channel] = image[row, col, channel]
    return snapshots


def _codec(
    predictor: _StubPredictor,
    entropy: _StubEntropy,
    *,
    bit_depth: int = 8,
) -> Codec:
    return Codec(
        PublicPredictorAdapter(predictor),
        PublicEntropyCoderAdapter(entropy),
        bit_depth=bit_depth,
    )


def test_encode_decode_traverse_causally_and_roundtrip_with_injected_stubs_passes() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    cursors = list(iter_traversal(2, 3))
    prediction = 7
    predictor = _StubPredictor(prediction)
    entropy = _StubEntropy()
    codec = _codec(predictor, entropy)

    encoded = codec.encode(image)

    assert isinstance(encoded, EncodedPayload)
    assert encoded.payload == b"payload"
    assert encoded.coder_metadata == b"coder-metadata"
    assert entropy.began
    assert entropy.finished
    assert entropy.metadata_exported
    assert [cursor for cursor, _ in predictor.predict_calls] == cursors
    assert [cursor for _, cursor, _ in entropy.encode_calls] == cursors
    snapshots = _expected_buffer_snapshots(image, cursors)
    for (cursor, predictor_snapshot), (residual, entropy_cursor, entropy_snapshot), expected in zip(
        predictor.predict_calls, entropy.encode_calls, snapshots, strict=True
    ):
        assert entropy_cursor == cursor
        np.testing.assert_array_equal(predictor_snapshot, expected)
        np.testing.assert_array_equal(entropy_snapshot, expected)
        actual = int(image[cursor[1], cursor[2], cursor[0]])
        assert residual == actual - prediction

    decode_predictor = _StubPredictor(prediction)
    decode_entropy = _StubEntropy(decode_residuals=entropy.encoded_residuals)
    decoder = _codec(decode_predictor, decode_entropy)
    decoded = decoder.decode(encoded.payload, encoded.coder_metadata, 2, 3)

    assert decode_entropy.start_decoder_calls == [(b"payload", b"coder-metadata")]
    assert [cursor for cursor, _ in decode_predictor.predict_calls] == cursors
    assert [cursor for _, cursor, _ in decode_entropy.decode_calls] == cursors
    for (cursor, predictor_snapshot), (residual, entropy_cursor, entropy_snapshot), expected in zip(
        decode_predictor.predict_calls,
        decode_entropy.decode_calls,
        snapshots,
        strict=True,
    ):
        assert entropy_cursor == cursor
        np.testing.assert_array_equal(predictor_snapshot, expected)
        np.testing.assert_array_equal(entropy_snapshot, expected)
        actual = int(image[cursor[1], cursor[2], cursor[0]])
        assert prediction + residual == actual
    np.testing.assert_array_equal(decoded, image)


def test_codec_orders_stream_boundaries_around_predict_and_residual_passes() -> None:
    image = build_image(height=1, width=1, seed=DEFAULT_SEED)
    encode_events: list[str] = []
    codec = _codec(_StubPredictor(0, events=encode_events), _StubEntropy(events=encode_events))
    encoded = codec.encode(image)
    assert encode_events[0] == "begin_encoder"
    assert encode_events[1:-2] == ["predict", "encode_residual"] * 3
    assert encode_events[-2:] == ["finish", "export_coder_metadata"]

    decode_events: list[str] = []
    decoder = _codec(
        _StubPredictor(0, events=decode_events),
        _StubEntropy(decode_residuals=[0, 0, 0], events=decode_events),
    )
    decoder.decode(encoded.payload, encoded.coder_metadata, 1, 1)
    assert decode_events[0] == "start_decoder"
    assert decode_events[1:] == ["predict", "decode_residual"] * 3


def test_decode_accepts_boundary_sample_range_passes() -> None:
    codec = _codec(_StubPredictor(1), _StubEntropy(decode_residuals=[-1, 254, 0]))
    decoded = codec.decode(b"payload", b"metadata", 1, 1)
    assert decoded[0, 0, 0] == 0
    assert decoded[0, 0, 1] == 255
    assert decoded[0, 0, 2] == 1


def test_encode_decode_never_expose_current_future_or_later_channel_values_passes() -> None:
    sentinel = 255
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    image[...] = sentinel
    cursors = list(iter_traversal(2, 2))
    snapshots = _expected_buffer_snapshots(image, cursors)
    encode_predictor = _StubPredictor(0)
    encode_entropy = _StubEntropy()
    _codec(encode_predictor, encode_entropy).encode(image)
    for (_, predictor_snapshot), (residual, _, entropy_snapshot), expected in zip(
        encode_predictor.predict_calls, encode_entropy.encode_calls, snapshots, strict=True
    ):
        np.testing.assert_array_equal(predictor_snapshot, expected)
        np.testing.assert_array_equal(entropy_snapshot, expected)
        assert residual == sentinel
    assert encode_entropy.encoded_residuals == [sentinel] * len(cursors)

    decode_predictor = _StubPredictor(0)
    decode_entropy = _StubEntropy(decode_residuals=[sentinel] * len(cursors))
    decoded = _codec(decode_predictor, decode_entropy).decode(b"payload", b"metadata", 2, 2)
    for (_, predictor_snapshot), (_, _, entropy_snapshot), expected in zip(
        decode_predictor.predict_calls, decode_entropy.decode_calls, snapshots, strict=True
    ):
        np.testing.assert_array_equal(predictor_snapshot, expected)
        np.testing.assert_array_equal(entropy_snapshot, expected)
    assert np.all(decoded == sentinel)


@pytest.mark.parametrize(
    ("prediction", "residual", "actual"),
    [(10, -11, -1), (10, 246, 256)],
    ids=["below-zero", "above-max"],
)
def test_decode_rejects_reconstructed_sample_outside_range_fails(
    prediction: int, residual: int, actual: int
) -> None:
    codec = _codec(_StubPredictor(prediction), _StubEntropy(decode_residuals=[residual, 0, 0]))
    with pytest.raises(
        ValueError,
        match=(
            rf"Decoded sample out of range at \(channel=0, row=0, col=0\): "
            rf"{actual} is not in \[0, 255\]"
        ),
    ):
        codec.decode(b"payload", b"metadata", 1, 1)


def test_encode_decode_reject_malformed_images_and_dimensions_before_starting_fails() -> None:
    for bit_depth in (0, 16):
        with pytest.raises(ValueError, match=f"Unsupported bit depth: {bit_depth}"):
            _codec(_StubPredictor(), _StubEntropy(), bit_depth=bit_depth)
    for image, error, message in (
        ([[[0, 0, 0]]], TypeError, r"must be a numpy\.ndarray"),
        (np.zeros((2, 2), dtype=np.uint8), ValueError, "must have shape"),
        (np.zeros((2, 2, 2), dtype=np.uint8), ValueError, "must have 3 channels"),
        (np.empty((0, 2, 3), dtype=np.uint8), ValueError, "dimensions must be positive"),
        (np.zeros((2, 2, 3), dtype=np.int16), ValueError, "must have dtype uint8"),
    ):
        entropy = _StubEntropy()
        with pytest.raises(error, match=message):
            _codec(_StubPredictor(), entropy).encode(cast(np.ndarray, image))
        assert not entropy.began
    for height, width in ((0, 2), (2, 0), (-1, 2)):
        entropy = _StubEntropy()
        with pytest.raises(ValueError, match="Image dimensions must be positive"):
            _codec(_StubPredictor(), entropy).decode(b"payload", b"metadata", height, width)
        assert not entropy.started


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
    attempted = False

    def attempt_reentrant_use() -> None:
        nonlocal attempted
        if attempted:
            return
        attempted = True
        codec = codec_ref[0]
        with pytest.raises(RuntimeError, match="already processing a stream"):
            codec.encode(image)
        with pytest.raises(RuntimeError, match="reset requires an idle codec"):
            codec.reset()

    codec = _codec(_StubPredictor(), _CallbackEntropy(attempt_reentrant_use))
    codec_ref.append(codec)
    encoded = codec.encode(image)
    reused = codec.encode(image)
    assert reused == encoded
    assert encoded == EncodedPayload(payload=b"payload", coder_metadata=b"coder-metadata")


def test_codec_rejects_concurrent_stream_use_and_recovers_passes() -> None:
    image = build_image(height=1, width=2, seed=DEFAULT_SEED)
    entered = threading.Event()
    release = threading.Event()
    codec = _codec(_BlockingPredictor(entered, release), _StubEntropy())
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
    codec = _codec(_StubPredictor(0), entropy)
    with pytest.raises(ValueError, match="encode failure"):
        codec.encode(image)
    encoded = codec.encode(image)
    fresh_encoded = _codec(_StubPredictor(0), _StubEntropy()).encode(image)
    assert encoded == fresh_encoded

    decode_entropy = _FailOnceEntropy(decode_residuals=entropy.encoded_residuals)
    decode_codec = _codec(_StubPredictor(0), decode_entropy)
    with pytest.raises(ValueError, match="decode failure"):
        decode_codec.decode(encoded.payload, encoded.coder_metadata, 2, 2)
    decoded = decode_codec.decode(encoded.payload, encoded.coder_metadata, 2, 2)
    np.testing.assert_array_equal(decoded, image)


def test_explicit_public_adapters_delegate_to_validated_public_methods_passes() -> None:
    buffer = np.zeros((1, 1, 3), dtype=np.uint8)
    cursor: Cursor = (0, 0, 0)
    predictor_events: list[str] = []
    predictor = _ChannelStubPredictor(13, events=predictor_events)
    adapted_predictor = PublicPredictorAdapter(predictor)
    assert isinstance(adapted_predictor, TrustedPredictor)
    assert adapted_predictor.predictor_id == "stub"
    assert adapted_predictor.predict(buffer, cursor) == 13
    assert adapted_predictor.predict_trusted(buffer, cursor) == 13
    np.testing.assert_array_equal(adapted_predictor.predict_channel(buffer, 0), np.full((1, 1), 13))
    assert [called_cursor for called_cursor, _ in predictor.predict_calls] == [cursor, cursor]
    assert predictor_events == ["predict", "predict", "predict_channel"]

    entropy_events: list[str] = []
    entropy = _StubEntropy(decode_residuals=[5, -2], events=entropy_events)
    adapted_entropy = PublicEntropyCoderAdapter(entropy)
    assert isinstance(adapted_entropy, TrustedEntropyCoder)
    adapted_entropy.begin_encoder()
    adapted_entropy.encode_residual(1, buffer, 0, 0, 0)
    adapted_entropy.encode_residual_trusted(2, buffer, 0, 0, 0)
    assert adapted_entropy.finish() == b"payload"
    assert adapted_entropy.export_coder_metadata() == b"coder-metadata"
    adapted_entropy.start_decoder(b"payload", b"coder-metadata")
    assert adapted_entropy.decode_residual(buffer, 0, 0, 0) == 5
    assert adapted_entropy.decode_residual_trusted(buffer, 0, 0, 0) == -2
    assert entropy.encoded_residuals == [1, 2]
    assert [called_cursor for _, called_cursor, _ in entropy.encode_calls] == [cursor, cursor]
    assert [called_cursor for _, called_cursor, _ in entropy.decode_calls] == [cursor, cursor]
    assert entropy.start_decoder_calls == [(b"payload", b"coder-metadata")]
    assert entropy.finished
    assert entropy.metadata_exported
    assert entropy_events == [
        "begin_encoder",
        "encode_residual",
        "encode_residual",
        "finish",
        "export_coder_metadata",
        "start_decoder",
        "decode_residual",
        "decode_residual",
    ]


def test_codec_rejects_collaborators_without_trusted_protocols_fails() -> None:
    predictor = _StubPredictor()
    entropy = _StubEntropy()
    assert not isinstance(predictor, TrustedPredictor)
    assert not isinstance(entropy, TrustedEntropyCoder)

    with pytest.raises(TypeError, match="predictor must implement the TrustedPredictor protocol"):
        Codec(
            cast(TrustedPredictor, predictor),
            PublicEntropyCoderAdapter(entropy),
        )
    with pytest.raises(TypeError, match="entropy must implement the TrustedEntropyCoder protocol"):
        Codec(
            PublicPredictorAdapter(predictor),
            cast(TrustedEntropyCoder, entropy),
        )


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
    entropy = _StubEntropy()
    encoded = _codec(_StubPredictor(9), entropy).encode(image)
    decoded = _codec(
        _StubPredictor(9), _StubEntropy(decode_residuals=entropy.encoded_residuals)
    ).decode(encoded.payload, encoded.coder_metadata, 2, 2)
    np.testing.assert_array_equal(decoded, image)
