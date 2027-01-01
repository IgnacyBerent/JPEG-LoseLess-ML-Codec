"""Codec-boundary predictor protocol and factory contract.

Defines the injected ``Predictor`` interface (C-ADR-0001), deterministic
clamped integer predictions (C-ADR-0004), explicit codec-validated trusted
prediction (C-ADR-0007), the shared target contract (P-ADR-0006) and the
per-channel bundle distinction (P-ADR-0005). Predictors do not own traversal,
container handling, I/O or entropy coding.
"""

from typing import Protocol, runtime_checkable

import numpy as np

from jpg_compress.utils.pixels import DEFAULT_BIT_DEPTH, Cursor


@runtime_checkable
class Predictor(Protocol):
    """Injected pixel predictor at the codec boundary.

    Methods receive a canonical reconstructed G -> R -> B buffer, a cursor
    ``(channel, row, col)`` in progressive channel order, and the declared
    ``bit_depth``. Implementations are stateless for a fixed image, must not
    mutate the buffer, and may read only causal values per C-ADR-0002: never
    the current pixel, future pixels/rows or later channels. Results are
    clamped integers in ``[0, (1 << bit_depth) - 1]``.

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

        Returns:
            An ``int64`` array of shape ``(height, width)`` with clamped
            integer predictions.
        """
        ...


@runtime_checkable
class TrustedPredictor(Predictor, Protocol):
    """Predictor exposing a codec-validated hot-path prediction method."""

    def predict_trusted(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Predict one subpixel for a codec-validated buffer and cursor."""
        ...


class PredictorFactory(Protocol):
    """Composition-root factory contract for one stable predictor ID.

    Factories resolve through the registry and are invoked only by the
    composition root. ``loco_i`` needs no bundle; ML predictors require one
    validated per-channel G/R/B bundle (P-ADR-0005, C-ADR-0006).
    """

    def __call__(self, *, bundle: object | None = None) -> Predictor:
        """Construct a concrete predictor from an optional validated bundle.

        ``bundle`` is ``None`` for model-free predictors.

        Returns:
            A concrete predictor implementing :class:`Predictor`.
        """
        ...
