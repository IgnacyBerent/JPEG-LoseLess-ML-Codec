"""Dependency-injected codec loop over causal G -> R -> B raster traversal.

Implements the constructor-injected predictor/entropy contract of C-ADR-0001,
the causal traversal, channel order and reconstruction rules of C-ADR-0002 and
the deterministic clamped integer prediction and residual contract of
C-ADR-0004, with the container/coder-metadata interface boundaries of
C-ADR-0003 and C-ADR-0006, the selected entropy facade of E-ADR-0001 and
E-ADR-0004, the predictor selection/artifact boundaries of P-ADR-0001 and
P-ADR-0005, the trusted validated image boundary of C-ADR-0007 and the
prepared-codec sequential reuse lifecycle of C-ADR-0008.

The codec owns traversal, the canonical reconstructed buffer, residual
computation and pixel reconstruction. It receives a ``Predictor`` and an
``EntropyCoder`` facade through its constructor, constructs no concrete
collaborators, performs no file/model/process I/O and contains no container
logic. One configured codec graph may be reused sequentially across streams;
every :meth:`Codec.encode` and :meth:`Codec.decode` enters a fresh stream that
resets injected per-stream state, and concurrent/reentrant use is rejected.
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
    """Encoded payload bytes and deterministic coder metadata.

    Attributes:
        payload: Entropy-coded image payload bytes.
        coder_metadata: Deterministic coder metadata bytes exported after
            encoding for the container coder metadata section.
    """

    payload: bytes
    coder_metadata: bytes


class Codec:
    """Injected high-level codec loop for lossless image encoding/decoding.

    Traverses every subpixel in channel-major G -> R -> B raster order, uses
    only already reconstructed causal samples for prediction and entropy
    contexts, and reconstructs integers bit-exactly per C-ADR-0002 and
    C-ADR-0004. A prepared codec is reusable sequentially across independent
    streams; it is not safe for concurrent or reentrant use (C-ADR-0008).
    """

    def __init__(
        self,
        predictor: Predictor,
        entropy: EntropyCoder,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> None:
        """Bind injected collaborators and validate the supported bit depth.

        Args:
            predictor: Injected predictor implementing the ``Predictor``
                protocol.
            entropy: Injected entropy coder facade implementing the
                ``EntropyCoder`` protocol.
            bit_depth: Declared sample bit depth; only 8-bit samples are
                supported currently.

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
        """Verify the codec is idle before sequential stream reuse.

        Per-stream predictor/entropy/context state is reset explicitly by the
        encoder/decoder stream entry on the next :meth:`encode` or
        :meth:`decode`. Calling this between streams is safe; calling it while
        a stream is active raises because live state must not be shared.

        Raises:
            RuntimeError: If an encode or decode stream is currently active.
        """
        if not self._stream_lock.acquire(blocking=False):
            raise RuntimeError(
                "Codec is currently processing a stream; reset requires an idle codec."
            )
        self._stream_lock.release()

    def encode(self, image: np.ndarray) -> EncodedPayload:
        """Encode a canonical G -> R -> B image into payload and coder metadata.

        The reconstructed buffer starts empty and is updated with actual
        pixels only in traversal order after each residual is encoded, so
        predictions and entropy contexts see only already reconstructed causal
        values.

        Args:
            image: ``(height, width, 3)`` ``uint8`` canonical G -> R -> B
                image.

        Returns:
            The entropy payload bytes and deterministic coder metadata bytes.

        Raises:
            TypeError: If ``image`` is not a NumPy array.
            ValueError: If the image shape, channel count or dtype is invalid.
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

        Starts from an empty/zero reconstructed buffer, decodes one residual
        per subpixel in traversal order, reconstructs
        ``actual = predicted + residual``, validates the sample range and
        writes the result to the buffer.

        Args:
            payload: Encoded payload bytes from :meth:`encode`.
            coder_metadata: Coder metadata bytes from :meth:`encode`.
            height: Positive image height in pixels.
            width: Positive image width in pixels.

        Returns:
            The reconstructed ``(height, width, 3)`` ``uint8`` canonical
            G -> R -> B image.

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
