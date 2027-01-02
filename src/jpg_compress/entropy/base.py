"""Codec-boundary entropy facade and pure entropy-backend interfaces.

Defines the injected ``EntropyCoder`` protocol, the facade composition contract
of E-ADR-0004 and the selected entropy coders of E-ADR-0001/E-ADR-0005, plus the
pure ``EntropyBackend``, ``ResidualMapper`` and ``ContextModel`` contracts.
Backends accept only symbol/context IDs and bypass bits and never read pixels or
own mapping logic. These single canonical contracts have trusted hot-path
semantics (C-ADR-0007): real boundaries validate untrusted inputs, while
internal component methods trust validated buffers, cursors, ranges and stream
state. Explicit integrity and lifecycle checks remain in their owning modules.
"""

from typing import Protocol, runtime_checkable

import numpy as np

from jpg_compress.utils.pixels import DEFAULT_BIT_DEPTH, Cursor


@runtime_checkable
class EntropyCoder(Protocol):
    """High-level injected entropy coder facade at the codec boundary.

    Residual methods receive a canonical reconstructed G -> R -> B buffer and
    a cursor ``(channel, row, col)``; the codec loop owns traversal and
    reconstruction. Inputs are trusted after image/boundary validation.
    """

    def begin_encoder(self) -> None:
        """Reset state and start a fresh encoder stream for one image."""
        ...

    def encode_residual(
        self,
        residual: int,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> None:
        """Encode one signed residual at the current causal position.

        Args:
            residual: Signed residual for the current subpixel.
        """
        ...

    def finish(self) -> bytes:
        """Finalize the encoder stream and return the encoded payload bytes."""
        ...

    def export_coder_metadata(self) -> bytes:
        """Return deterministic coder metadata serialized after :meth:`finish`."""
        ...

    def start_decoder(self, payload: bytes, coder_metadata: bytes) -> None:
        """Reset decoder state and validate payload and coder metadata.

        Args:
            payload: Encoded payload bytes returned by :meth:`finish`.
            coder_metadata: Coder metadata bytes from
                :meth:`export_coder_metadata`.
        """
        ...

    def decode_residual(
        self,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> int:
        """Decode the next signed residual at the current causal position.

        Returns:
            The signed residual for the current subpixel.
        """
        ...


@runtime_checkable
class ResidualMapper(Protocol):
    """Deterministic invertible residual mapper injected into the facade."""

    @property
    def mapper_id(self) -> str:
        """Return the stable snake_case wire mapper ID."""
        ...

    def encode(self, residual: int) -> object:
        """Map a trusted signed residual to the backend representation for its ID."""
        ...

    def decode(self, symbol: int, sign: int = 0, mantissa: int = 0) -> int:
        """Inverse-map a trusted backend representation to a signed residual."""
        ...


@runtime_checkable
class HybridTokenComponents(Protocol):
    """Structural view of a hybrid token/sign/mantissa mapping result."""

    token: int
    sign: int
    mantissa: int


@runtime_checkable
class EntropyBackend(Protocol):
    """Pure symbol-coder backend shared by all entropy backends.

    After :meth:`start_encoder`/`start_decoder`, symbols lie in
    ``[0, alphabet_size - 1]`` and context IDs in ``[0, context_count - 1]``.
    Encoder methods trust validated symbol/context ranges; decoder methods
    trust validated context IDs while retaining payload and alphabet integrity
    checks.

    Attributes:
        backend_id: Stable snake_case wire backend ID, declared as a
            module-level ``Final`` constant.
        mapper_id: Stable snake_case wire ID of the residual mapper whose
            symbols this backend consumes.
    """

    @property
    def backend_id(self) -> str:
        """Return the stable wire backend ID."""
        ...

    @property
    def mapper_id(self) -> str:
        """Return the stable wire residual-mapper ID."""
        ...

    def start_encoder(self, context_count: int, alphabet_size: int) -> None:
        """Reset encoder state for one image stream.

        Args:
            context_count: Positive number of per-context model states.
            alphabet_size: Positive number of non-negative symbol values.
        """
        ...

    def encode_symbol(self, symbol: int, context: int) -> None:
        """Encode one non-negative mapped symbol in ``context``."""
        ...

    def encode_bypass(self, value: int, nbits: int) -> None:
        """Write ``nbits`` raw bits MSB-first to the backend bypass stream.

        Backends without a bypass stream reject this call clearly.
        """
        ...

    def finish(self) -> tuple[bytes, bytes]:
        """Finalize the encoder stream.

        Returns:
            Deterministic ``(coder_metadata, payload)`` bytes.
        """
        ...

    def start_decoder(self, coder_metadata: bytes, payload: bytes) -> None:
        """Reset decoder state and validate metadata for one image stream.

        Raises:
            ValueError: If the metadata or payload framing is invalid.
        """
        ...

    def decode_symbol(self, context: int) -> int:
        """Decode the next non-negative symbol for ``context``.

        Returns:
            The decoded symbol value.
        """
        ...

    def decode_bypass(self, nbits: int) -> int:
        """Read ``nbits`` raw bits MSB-first from the backend bypass stream.

        Backends without a bypass stream reject this call clearly.

        Returns:
            The unsigned integer assembled from the next ``nbits`` bits.
        """
        ...


@runtime_checkable
class ContextModel(Protocol):
    """Causal context-model operations consumed by the facade.

    Context lookup trusts codec-validated buffers, cursors and bit depths;
    bias-correction operations trust validated residuals and context IDs.
    """

    @property
    def context_model_id(self) -> str:
        """Return the stable wire context-model ID."""
        ...

    @property
    def context_count(self) -> int:
        """Return the positive number of context states."""
        ...

    @property
    def bias_correction_enabled(self) -> bool:
        """Return whether causal bias correction is configured."""
        ...

    def context_at(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Compute the context ID for one subpixel from validated inputs."""
        ...

    def reset_bias(self) -> None:
        """Clear per-context bias statistics for a fresh image."""
        ...

    def apply_bias(self, raw_residual: int, context: int) -> int:
        """Apply encoder-side bias correction."""
        ...

    def remove_bias(self, adjusted_residual: int, context: int) -> int:
        """Undo decoder-side bias correction."""
        ...

    def update_bias(self, raw_residual: int, context: int) -> None:
        """Update encoder or decoder bias state with one raw residual."""
        ...
