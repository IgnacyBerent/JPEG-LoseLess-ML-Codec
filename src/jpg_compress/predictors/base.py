"""Codec-boundary predictor protocol and factory contract.

Defines the injected ``Predictor`` interface of C-ADR-0001, the strictly causal
G -> R -> B access contract of C-ADR-0002 and the deterministic clamped integer
prediction rule of C-ADR-0004, together with the shared target contract of
P-ADR-0006 and the per-channel bundle distinction of P-ADR-0005.

Predictors receive the canonical reconstructed buffer and a causal cursor,
return one clamped integer prediction per subpixel, and never own traversal,
container handling, image loading, model loading or entropy coding. Streaming
``predict`` and batch ``predict_channel`` must agree bit-for-bit and must not
read the current pixel, future pixels or later channels. Implementations are
stateless for a fixed image and must not mutate the reconstructed buffer.
"""

from typing import Protocol, runtime_checkable

import numpy as np

from jpg_compress.utils.pixels import DEFAULT_BIT_DEPTH, Cursor


@runtime_checkable
class Predictor(Protocol):
    """Injected pixel predictor at the codec boundary.

    Attributes:
        predictor_id: Stable read-only wire predictor ID declared as a
            module-level ``Final`` constant, never derived from a class name.
    """

    @property
    def predictor_id(self) -> str:
        """Return the stable wire predictor ID."""
        ...

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Predict one subpixel at ``cursor`` using only causal values.

        Args:
            buffer: Canonical reconstructed G -> R -> B pixel buffer. Must not
                be mutated.
            cursor: Current position ``(channel, row, col)``.
            bit_depth: Declared image bit depth.

        Returns:
            The clamped integer prediction in ``[0, (1 << bit_depth) - 1]``.
        """
        ...

    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        """Predict one complete channel plane in batch.

        The result at ``[row, col]`` must equal
        ``predict(buffer, (channel, row, col), bit_depth=bit_depth)`` for every
        position, including boundaries, without reading current or future
        pixels or later channels.

        Args:
            buffer: Canonical reconstructed G -> R -> B pixel buffer. Must not
                be mutated.
            channel: Channel index in G -> R -> B order.
            bit_depth: Declared image bit depth.

        Returns:
            An ``int64`` array of shape ``(height, width)`` with clamped
            integer predictions.
        """
        ...


class PredictorFactory(Protocol):
    """Composition-root factory contract for one stable predictor ID.

    Factories are resolved through the registry and invoked only by the
    composition root. ``loco_i`` requires no model bundle; the ML predictor IDs
    require one validated per-channel G/R/B bundle loaded through T-0012.
    """

    def __call__(self, *, bundle: object | None = None) -> Predictor:
        """Construct a concrete predictor from an optional validated bundle.

        Args:
            bundle: Validated per-channel G/R/B model bundle for ML predictors,
                or ``None`` for model-free predictors.

        Returns:
            A concrete predictor implementing :class:`Predictor`.
        """
        ...
