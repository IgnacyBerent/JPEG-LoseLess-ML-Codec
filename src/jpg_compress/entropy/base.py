"""Codec-boundary entropy facade and pure entropy-backend interfaces.

Defines the high-level ``EntropyCoder`` protocol injected into the codec by
C-ADR-0001, implemented as the facade composed of injected residual mapper,
context model and backend components per E-ADR-0004 for the entropy coders
selected in E-ADR-0001, including the adaptive Golomb-Rice baseline of
E-ADR-0005. Also defines the pure ``EntropyBackend`` symbol-coder contract and
the ``ResidualMapper`` contract. The backend boundary is pure: it
accepts only symbol/context IDs and bypass bits, holds symbol and bitstream
state, and never reads pixel buffers, computes contexts or owns residual-mapper
logic. Serialization and component IDs follow the deterministic stable-ID
contract of C-ADR-0003 and C-ADR-0004, and collaborators are injected at the
boundary per C-ADR-0001.
"""

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class EntropyCoder(Protocol):
    """High-level injected entropy coder facade at the codec boundary."""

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
        """Encode one signed residual at a causal image position.

        Args:
            residual: Signed residual for the current subpixel.
            reconstructed_image: Canonical G -> R -> B reconstructed buffer.
            channel: Channel index in G -> R -> B order.
            row: Raster row of the current subpixel.
            col: Raster column of the current subpixel.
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
            coder_metadata: Coder metadata bytes returned by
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
        """Decode the next signed residual at a causal image position.

        Args:
            reconstructed_image: Canonical G -> R -> B reconstructed buffer.
            channel: Channel index in G -> R -> B order.
            row: Raster row of the current subpixel.
            col: Raster column of the current subpixel.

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
        """Map a signed residual to the backend representation for its ID."""
        ...

    def decode(self, symbol: int) -> int:
        """Inverse-map a backend representation to a signed residual."""
        ...


@runtime_checkable
class EntropyBackend(Protocol):
    """Pure symbol-coder backend shared by all entropy backends.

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
        """Encode one non-negative mapped symbol in ``context``.

        Args:
            symbol: Symbol value in ``[0, alphabet_size - 1]``.
            context: Context ID in ``[0, context_count - 1]``.
        """
        ...

    def encode_bypass(self, value: int, nbits: int) -> None:
        """Write ``nbits`` raw bits to the backend bypass stream.

        Backends without a bypass stream, such as Golomb-Rice, reject this call
        clearly.

        Args:
            value: Non-negative integer fitting in ``nbits`` bits.
            nbits: Non-negative number of bits to write MSB-first.
        """
        ...

    def finish(self) -> tuple[bytes, bytes]:
        """Finalize the encoder stream.

        Returns:
            A ``(coder_metadata, payload)`` tuple of deterministic bytes.
        """
        ...

    def start_decoder(self, coder_metadata: bytes, payload: bytes) -> None:
        """Reset decoder state and validate metadata for one image stream.

        Args:
            coder_metadata: Metadata bytes returned by :meth:`finish`.
            payload: Encoded payload bytes returned by :meth:`finish`.

        Raises:
            ValueError: If the metadata or payload framing is invalid.
        """
        ...

    def decode_symbol(self, context: int) -> int:
        """Decode the next non-negative symbol for ``context``.

        Args:
            context: Context ID in ``[0, context_count - 1]``.

        Returns:
            The decoded symbol value.
        """
        ...

    def decode_bypass(self, nbits: int) -> int:
        """Read ``nbits`` raw bits from the backend bypass stream.

        Backends without a bypass stream, such as Golomb-Rice, reject this call
        clearly.

        Args:
            nbits: Non-negative number of bits to read MSB-first.

        Returns:
            The unsigned integer assembled from the next ``nbits`` bits.
        """
        ...
