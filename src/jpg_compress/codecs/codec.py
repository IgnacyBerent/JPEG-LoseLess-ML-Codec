"""Dependency-injected codec loop over causal G -> R -> B raster traversal.

Owns traversal, the reconstructed buffer, residual computation and pixel
reconstruction; receives ``Predictor`` and ``EntropyCoder`` through its
constructor, constructs no concrete collaborators, performs no I/O and owns no
container logic. One prepared codec is reused sequentially across streams;
concurrent or reentrant use is rejected (C-ADR-0001, C-ADR-0002, C-ADR-0003,
C-ADR-0004, C-ADR-0006, C-ADR-0008, E-ADR-0001, E-ADR-0004, P-ADR-0001,
P-ADR-0005).
"""

from collections.abc import Callable
from threading import Lock
from typing import NamedTuple, cast

import numpy as np

from jpg_compress.entropy.base import EntropyCoder
from jpg_compress.predictors.base import Predictor
from jpg_compress.utils.fixedpoint import residual as compute_residual
from jpg_compress.utils.pixels import (
    DEFAULT_BIT_DEPTH,
    ImageSpec,
    iter_traversal,
    validate_bit_depth,
)


class EncodedPayload(NamedTuple):
    """Encoded payload bytes and deterministic coder metadata."""

    payload: bytes
    coder_metadata: bytes


class Codec:
    """Injected high-level codec loop for lossless image encoding/decoding.

    A prepared codec is reusable sequentially across independent streams; it is
    not safe for concurrent or reentrant use (C-ADR-0008).
    """

    def __init__(
        self,
        predictor: Predictor,
        entropy: EntropyCoder,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> None:
        """Bind injected collaborators and validate the supported bit depth.

        Raises:
            ValueError: If ``bit_depth`` is unsupported.
        """
        self._predictor = predictor
        self._entropy = entropy
        self._bit_depth = validate_bit_depth(bit_depth)
        self._stream_lock = Lock()
        self._predict: Callable[..., int] = cast(
            Callable[..., int],
            getattr(predictor, "predict_trusted", predictor.predict),
        )
        self._encode_residual: Callable[[int, np.ndarray, int, int, int], None] = cast(
            Callable[[int, np.ndarray, int, int, int], None],
            getattr(entropy, "_encode_residual_trusted", entropy.encode_residual),
        )
        self._decode_residual: Callable[[np.ndarray, int, int, int], int] = cast(
            Callable[[np.ndarray, int, int, int], int],
            getattr(entropy, "_decode_residual_trusted", entropy.decode_residual),
        )

    @property
    def bit_depth(self) -> int:
        """Return the declared sample bit depth for this codec session."""
        return self._bit_depth

    def reset(self) -> None:
        """Verify the codec is idle; per-stream state resets on stream entry.

        Raises:
            RuntimeError: If an encode or decode stream is currently active.
        """
        if not self._stream_lock.acquire(blocking=False):
            raise RuntimeError(
                "Codec is currently processing a stream; reset requires an idle codec."
            )
        self._stream_lock.release()

    def encode(self, image: np.ndarray) -> EncodedPayload:
        """Encode a canonical image into payload and coder metadata.

        Reconstructs in traversal order so predictors and contexts see only
        causal values.

        Raises:
            TypeError: If ``image`` is not a NumPy array.
            ValueError: If image shape, channel count or dtype is invalid.
        """
        spec = ImageSpec.from_buffer(image, bit_depth=self._bit_depth)
        self._enter_stream()
        try:
            reconstructed = spec.allocate_buffer()
            self._entropy.begin_encoder()
            predictor_predict = self._predict
            encode_residual = self._encode_residual
            bit_depth = self._bit_depth
            for cursor in iter_traversal(spec.height, spec.width):
                channel, row, col = cursor
                predicted = predictor_predict(
                    reconstructed,
                    cursor,
                    bit_depth=bit_depth,
                )
                actual = int(image[row, col, channel])
                residual = int(compute_residual(actual, predicted))
                encode_residual(
                    residual,
                    reconstructed,
                    channel,
                    row,
                    col,
                )
                reconstructed[row, col, channel] = actual
            payload = self._entropy.finish()
            coder_metadata = self._entropy.export_coder_metadata()
            return EncodedPayload(payload=payload, coder_metadata=coder_metadata)
        finally:
            self._leave_stream()

    def decode(
        self,
        payload: bytes,
        coder_metadata: bytes,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Decode payload bytes into a canonical G -> R -> B image.

        Reconstructs ``actual = predicted + residual`` in traversal order and
        rejects out-of-range samples.

        Raises:
            TypeError: If ``payload`` or ``coder_metadata`` is not bytes.
            ValueError: If dimensions are invalid, the entropy decoder rejects
                the payload/metadata, or a reconstructed sample lies outside
                ``[0, (1 << bit_depth) - 1]``.
        """
        spec = ImageSpec.from_dimensions(height, width, bit_depth=self._bit_depth)
        self._enter_stream()
        try:
            self._entropy.start_decoder(payload, coder_metadata)
            reconstructed = spec.allocate_buffer()
            maximum = spec.max_sample
            predictor_predict = self._predict
            decode_residual = self._decode_residual
            bit_depth = self._bit_depth
            for cursor in iter_traversal(spec.height, spec.width):
                channel, row, col = cursor
                predicted = predictor_predict(
                    reconstructed,
                    cursor,
                    bit_depth=bit_depth,
                )
                decoded_residual = decode_residual(
                    reconstructed,
                    channel,
                    row,
                    col,
                )
                actual = int(predicted) + int(decoded_residual)
                if actual < 0 or actual > maximum:
                    raise ValueError(
                        "Decoded sample out of range at "
                        f"(channel={channel}, row={row}, col={col}): {actual} is not in "
                        f"[0, {maximum}]; corrupt or mismatched payload."
                    )
                reconstructed[row, col, channel] = actual
            return reconstructed
        finally:
            self._leave_stream()

    def _enter_stream(self) -> None:
        if not self._stream_lock.acquire(blocking=False):
            raise RuntimeError(
                "Codec is already processing a stream; prepared codecs must be used "
                "sequentially and never concurrently or reentrantly."
            )

    def _leave_stream(self) -> None:
        self._stream_lock.release()
