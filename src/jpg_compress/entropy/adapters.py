"""Explicit adapters from public entropy collaborators to trusted contracts.

Public-only mappers, context models, backends and entropy coders remain
validated through their public methods. Each adapter implements the matching
explicit trusted protocol by delegating to those public operations; capability
selection happens at the composition boundary, never through runtime probing
(C-ADR-0001, C-ADR-0007, E-ADR-0004).
"""

from typing import Protocol, cast

import numpy as np

from jpg_compress.entropy.base import (
    ContextModelContract,
    EntropyBackend,
    EntropyCoder,
    ResidualMapper,
)
from jpg_compress.entropy.mappers import HYBRID_TOKEN_MAPPER_ID
from jpg_compress.utils.pixels import DEFAULT_BIT_DEPTH, Cursor


class _HybridTokenPublicMapper(Protocol):
    def decode(self, token: int, sign: int = 0, mantissa: int = 0) -> int: ...


class PublicResidualMapperAdapter:
    """Adapt a public ``ResidualMapper`` to the trusted mapper contract."""

    def __init__(self, mapper: ResidualMapper) -> None:
        """Bind the public mapper whose validated operations are delegated."""
        self._mapper = mapper

    @property
    def mapper_id(self) -> str:
        """Return the wrapped mapper's stable wire ID."""
        return self._mapper.mapper_id

    def encode(self, residual: int) -> object:
        """Map a residual through the wrapped public implementation."""
        return self._mapper.encode(residual)

    def encode_trusted(self, residual: int) -> object:
        """Delegate the trusted map path to the wrapped public encoding."""
        return self._mapper.encode(residual)

    def decode_trusted(
        self,
        symbol: int,
        sign: int = 0,
        mantissa: int = 0,
        /,
    ) -> int:
        """Delegate the trusted inverse-map path to the public implementation."""
        return self.decode(symbol, sign, mantissa)

    def decode(self, symbol: int, sign: int = 0, mantissa: int = 0) -> int:
        """Inverse-map through the wrapped public implementation."""
        if self._mapper.mapper_id == HYBRID_TOKEN_MAPPER_ID:
            return cast(_HybridTokenPublicMapper, self._mapper).decode(symbol, sign, mantissa)
        return self._mapper.decode(symbol)


class PublicEntropyBackendAdapter:
    """Adapt a public ``EntropyBackend`` to the trusted backend contract."""

    def __init__(self, backend: EntropyBackend) -> None:
        """Bind the public backend whose validated operations are delegated."""
        self._backend = backend

    @property
    def backend_id(self) -> str:
        """Return the wrapped backend's stable wire ID."""
        return self._backend.backend_id

    @property
    def mapper_id(self) -> str:
        """Return the wrapped backend's required mapper wire ID."""
        return self._backend.mapper_id

    def start_encoder(self, context_count: int, alphabet_size: int) -> None:
        """Reset the wrapped encoder state."""
        self._backend.start_encoder(context_count, alphabet_size)

    def encode_symbol(self, symbol: int, context: int) -> None:
        """Encode a symbol through the wrapped public method."""
        self._backend.encode_symbol(symbol, context)

    def encode_bypass(self, value: int, nbits: int) -> None:
        """Write bypass bits through the wrapped public method."""
        self._backend.encode_bypass(value, nbits)

    def finish(self) -> tuple[bytes, bytes]:
        """Finalize the wrapped encoder stream."""
        return self._backend.finish()

    def start_decoder(self, coder_metadata: bytes, payload: bytes) -> None:
        """Reset the wrapped decoder state."""
        self._backend.start_decoder(coder_metadata, payload)

    def decode_symbol(self, context: int) -> int:
        """Decode a symbol through the wrapped public method."""
        return self._backend.decode_symbol(context)

    def decode_bypass(self, nbits: int) -> int:
        """Read bypass bits through the wrapped public method."""
        return self._backend.decode_bypass(nbits)

    def encode_symbol_trusted(self, symbol: int, context: int) -> None:
        """Delegate the trusted symbol path to the wrapped public encoding."""
        self._backend.encode_symbol(symbol, context)

    def decode_symbol_trusted(self, context: int) -> int:
        """Delegate the trusted symbol path to the wrapped public decoding."""
        return self._backend.decode_symbol(context)


class PublicContextModelAdapter:
    """Adapt a public context model to the trusted context contract."""

    def __init__(self, context_model: ContextModelContract) -> None:
        """Bind the public context model whose validated context is delegated."""
        self._context_model = context_model

    @property
    def context_model_id(self) -> str:
        """Return the wrapped context model's stable wire ID."""
        return self._context_model.context_model_id

    @property
    def context_count(self) -> int:
        """Return the wrapped context model's context count."""
        return self._context_model.context_count

    @property
    def bias_correction_enabled(self) -> bool:
        """Return the wrapped context model's bias-correction flag."""
        return self._context_model.bias_correction_enabled

    def context_at(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Compute a context through the wrapped public implementation."""
        return self._context_model.context_at(buffer, cursor, bit_depth=bit_depth)

    def context_at_trusted(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Delegate the trusted context lookup to the public method."""
        return self._context_model.context_at(buffer, cursor, bit_depth=bit_depth)

    def reset_bias(self) -> None:
        """Clear the wrapped context model's bias state."""
        self._context_model.reset_bias()

    def apply_bias(self, raw_residual: int, context: int) -> int:
        """Apply encoder-side bias correction through the wrapped model."""
        return self._context_model.apply_bias(raw_residual, context)

    def remove_bias(self, adjusted_residual: int, context: int) -> int:
        """Undo decoder-side bias correction through the wrapped model."""
        return self._context_model.remove_bias(adjusted_residual, context)

    def update_bias(self, raw_residual: int, context: int) -> None:
        """Update the wrapped context model's bias state."""
        self._context_model.update_bias(raw_residual, context)


class PublicEntropyCoderAdapter:
    """Adapt a public ``EntropyCoder`` to the trusted codec boundary contract."""

    def __init__(self, entropy: EntropyCoder) -> None:
        """Bind the public entropy coder whose validated operations are delegated."""
        self._entropy = entropy

    def begin_encoder(self) -> None:
        """Reset the wrapped entropy encoder state."""
        self._entropy.begin_encoder()

    def encode_residual(
        self,
        residual: int,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> None:
        """Encode one residual through the wrapped public implementation."""
        self._entropy.encode_residual(residual, reconstructed_image, channel, row, col)

    def encode_residual_trusted(
        self,
        residual: int,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> None:
        """Delegate the trusted encode path to the public validated method."""
        self._entropy.encode_residual(residual, reconstructed_image, channel, row, col)

    def finish(self) -> bytes:
        """Finalize the wrapped entropy encoder stream."""
        return self._entropy.finish()

    def export_coder_metadata(self) -> bytes:
        """Return the wrapped entropy coder's exported metadata."""
        return self._entropy.export_coder_metadata()

    def start_decoder(self, payload: bytes, coder_metadata: bytes) -> None:
        """Reset the wrapped entropy decoder state."""
        self._entropy.start_decoder(payload, coder_metadata)

    def decode_residual(
        self,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> int:
        """Decode one residual through the wrapped public implementation."""
        return self._entropy.decode_residual(reconstructed_image, channel, row, col)

    def decode_residual_trusted(
        self,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> int:
        """Delegate the trusted decode path to the public validated method."""
        return self._entropy.decode_residual(reconstructed_image, channel, row, col)
