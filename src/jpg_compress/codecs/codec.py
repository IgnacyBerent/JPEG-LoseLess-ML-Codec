"""Dependency-injected codec loop over causal G -> R -> B raster traversal.

Implements the constructor-injected predictor/entropy contract of C-ADR-0001,
the causal traversal, channel order and reconstruction rules of C-ADR-0002 and
the deterministic clamped integer prediction and residual contract of
C-ADR-0004, with the container/coder-metadata interface boundaries of
C-ADR-0003 and C-ADR-0006, the selected entropy facade of E-ADR-0001 and
E-ADR-0004 and the predictor selection/artifact boundaries of P-ADR-0001 and
P-ADR-0005.

The codec owns traversal, the canonical reconstructed buffer, residual
computation and pixel reconstruction. It receives a ``Predictor`` and an
``EntropyCoder`` facade through its constructor, constructs no concrete
collaborators, performs no file/model/process I/O and contains no container
logic.
"""

from typing import NamedTuple

import numpy as np

from jpg_compress.entropy.base import EntropyCoder
from jpg_compress.predictors.base import Predictor
from jpg_compress.utils.fixedpoint import residual as compute_residual
from jpg_compress.utils.pixels import (
    CHANNEL_COUNT,
    DEFAULT_BIT_DEPTH,
    iter_traversal,
    validate_bit_depth,
    validate_canonical_buffer,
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
    C-ADR-0004.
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

    @property
    def bit_depth(self) -> int:
        """Return the declared sample bit depth for this codec session."""
        return self._bit_depth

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
        validate_canonical_buffer(image, bit_depth=self._bit_depth)
        height = int(image.shape[0])
        width = int(image.shape[1])
        reconstructed = _new_reconstructed_buffer(height, width, bit_depth=self._bit_depth)
        self._entropy.begin_encoder()
        for cursor in iter_traversal(height, width):
            channel, row, col = cursor
            predicted = self._predictor.predict(
                reconstructed,
                cursor,
                bit_depth=self._bit_depth,
            )
            actual = int(image[row, col, channel])
            residual = int(compute_residual(actual, predicted))
            self._entropy.encode_residual(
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
        _validate_dimensions(height, width)
        self._entropy.start_decoder(payload, coder_metadata)
        reconstructed = _new_reconstructed_buffer(height, width, bit_depth=self._bit_depth)
        maximum = (1 << self._bit_depth) - 1
        for cursor in iter_traversal(height, width):
            channel, row, col = cursor
            predicted = self._predictor.predict(
                reconstructed,
                cursor,
                bit_depth=self._bit_depth,
            )
            decoded_residual = self._entropy.decode_residual(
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


def _new_reconstructed_buffer(height: int, width: int, *, bit_depth: int) -> np.ndarray:
    validate_bit_depth(bit_depth)
    return np.zeros((height, width, CHANNEL_COUNT), dtype=np.uint8)


def _validate_dimensions(height: int, width: int) -> None:
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive; got ({height}, {width}).")
