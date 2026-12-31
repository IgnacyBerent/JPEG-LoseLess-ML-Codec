"""High-level entropy coder facade composing injected mapper, context and backend.

Implements the codec-boundary ``EntropyCoder`` facade of C-ADR-0001 and the
component composition, streaming residual contract and coder metadata of
E-ADR-0004, E-ADR-0001 and E-ADR-0005 under the deterministic integer contract
of C-ADR-0004 and the deterministic metadata/accounting rules of C-ADR-0003.
The facade receives a residual mapper, shared context model and pure entropy
backend through constructor injection; it never constructs concrete
collaborators, reads global state, loads models or performs container I/O.

Coder metadata is compact sorted-key UTF-8 JSON with schema version
``CODER_METADATA_SCHEMA_VERSION`` and exact keys ``schema_version``,
``context_model_id``, ``context_model_config`` (``context_count``),
``mapper_id``, ``backend_id``, ``bias_correction``, ``bias_parameters``
(``rescale_threshold``) and ``backend_metadata`` (canonical base64 of the
backend's deterministic ``finish`` metadata bytes). Backend metadata/tables are
preserved verbatim in that section so their size stays part of compressed
accounting per C-ADR-0003.
"""

import base64
import binascii
import json
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType
from typing import Final, Protocol, cast

import numpy as np

from jpg_compress.entropy.base import EntropyBackend, ResidualMapper
from jpg_compress.entropy.context import (
    BIAS_RESCALE_THRESHOLD,
    CONTEXT_MODEL_ID,
    ContextModel,
)
from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID
from jpg_compress.entropy.mappers import (
    ALPHABET_SIZE,
    HYBRID_TOKEN_MAPPER_ID,
    MAX_RESIDUAL,
    ZIGZAG_MAPPER_ID,
)

CODER_METADATA_SCHEMA_VERSION: Final = 1
RANGE_BACKEND_ID: Final = "range"
RANS_BACKEND_ID: Final = "rans"

SUPPORTED_CONTEXT_MODEL_IDS: Final[tuple[str, ...]] = (CONTEXT_MODEL_ID,)
SUPPORTED_MAPPER_IDS: Final[tuple[str, ...]] = (
    ZIGZAG_MAPPER_ID,
    HYBRID_TOKEN_MAPPER_ID,
)
SUPPORTED_BACKEND_IDS: Final[tuple[str, ...]] = (
    GOLOMB_RICE_BACKEND_ID,
    RANGE_BACKEND_ID,
    RANS_BACKEND_ID,
)
BACKEND_MAPPER_COMPATIBILITY: Final[Mapping[str, str]] = MappingProxyType(
    {
        GOLOMB_RICE_BACKEND_ID: ZIGZAG_MAPPER_ID,
        RANGE_BACKEND_ID: HYBRID_TOKEN_MAPPER_ID,
        RANS_BACKEND_ID: HYBRID_TOKEN_MAPPER_ID,
    }
)
MAPPER_ALPHABET_SIZES: Final[Mapping[str, int]] = MappingProxyType(
    {
        ZIGZAG_MAPPER_ID: 2 * MAX_RESIDUAL + 1,
        HYBRID_TOKEN_MAPPER_ID: ALPHABET_SIZE,
    }
)

_MODE_IDLE: Final = "idle"
_MODE_ENCODING: Final = "encoding"
_MODE_FINISHED: Final = "finished"
_MODE_DECODING: Final = "decoding"
_METADATA_KEYS: Final = frozenset(
    {
        "schema_version",
        "context_model_id",
        "context_model_config",
        "mapper_id",
        "backend_id",
        "bias_correction",
        "bias_parameters",
        "backend_metadata",
    }
)
_CONTEXT_CONFIG_KEYS: Final = frozenset({"context_count"})
_BIAS_PARAMETER_KEYS: Final = frozenset({"rescale_threshold"})


class _HybridTokenComponents(Protocol):
    token: int
    sign: int
    mantissa: int


class _HybridTokenDecoder(Protocol):
    def decode(self, token: int, sign: int = 0, mantissa: int = 0) -> int: ...


@dataclass(frozen=True)
class _ParsedCoderMetadata:
    context_model_id: str
    context_count: int
    mapper_id: str
    backend_id: str
    bias_correction: bool
    backend_metadata: bytes


class EntropyCoderFacade:
    """High-level injected entropy coder facade.

    Composes one injected residual mapper, shared context model and pure
    entropy backend. Encoder and decoder share the same context computation,
    optional causal bias correction and residual mapping; the codec loop owns
    traversal, reconstruction and writing the current pixel.
    """

    def __init__(
        self,
        mapper: ResidualMapper,
        context_model: ContextModel,
        backend: EntropyBackend,
        *,
        bias_correction: bool | None = None,
    ) -> None:
        """Bind and validate injected collaborators and bias configuration.

        Args:
            mapper: Residual mapper implementing :class:`ResidualMapper`.
            context_model: Shared causal context model.
            backend: Pure entropy backend implementing :class:`EntropyBackend`.
            bias_correction: Optional bias-correction enable flag. ``None``
                follows the injected context model's configured flag, which is
                disabled by default; an explicit value must match the context
                model configuration.

        Raises:
            TypeError: If ``bias_correction`` is neither boolean nor ``None``.
            ValueError: If component IDs are missing/unknown/incompatible or
                the bias configuration contradicts the context model.
        """
        self._mapper = mapper
        self._context_model = context_model
        self._backend = backend
        self._mapper_id = _validate_mapper_id(mapper)
        self._context_model_id = _validate_context_model_id(context_model)
        self._backend_id, backend_mapper_id = _validate_backend(backend)
        _validate_compatibility(self._mapper_id, self._backend_id, backend_mapper_id)
        self._context_count = _read_context_count(context_model)
        self._bias_correction = _resolve_bias_correction(
            bias_correction=bias_correction,
            context_model=context_model,
        )
        self._mode = _MODE_IDLE
        self._coder_metadata: bytes | None = None

    def begin_encoder(self) -> None:
        """Reset state and start a fresh encoder stream for one image."""
        alphabet_size = _encoder_alphabet_size(
            mapper_id=self._mapper_id,
            bias_correction=self._bias_correction,
        )
        self._backend.start_encoder(self._context_count, alphabet_size)
        if self._bias_correction:
            self._context_model.reset_bias()
        self._coder_metadata = None
        self._mode = _MODE_ENCODING

    def encode_residual(
        self,
        residual: int,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> None:
        """Encode one signed residual using the causal reconstructed buffer.

        Args:
            residual: Signed residual for the positional subpixel.
            reconstructed_image: Canonical G -> R -> B reconstructed buffer.
            channel: Channel index in G -> R -> B order.
            row: Raster row of the current subpixel.
            col: Raster column of the current subpixel.

        Raises:
            RuntimeError: If no encoder stream is active.
            TypeError: If ``residual`` is not an integer or is a boolean.
        """
        if self._mode != _MODE_ENCODING:
            raise RuntimeError("Entropy encoder is not active; call begin_encoder first.")
        raw_residual = _require_integer(residual, "residual")
        context = _context_at(self._context_model, reconstructed_image, channel, row, col)
        adjusted = self._apply_bias(raw_residual, context)
        self._encode_adjusted(adjusted, context)
        if self._bias_correction:
            self._context_model.update_bias(raw_residual, context)

    def finish(self) -> bytes:
        """Finalize the backend stream and return the encoded payload bytes.

        Returns:
            The encoded payload bytes. Coder metadata is cached at the same
            time for :meth:`export_coder_metadata`.

        Raises:
            RuntimeError: If no encoder stream is active or it was already
                finalized.
        """
        if self._mode != _MODE_ENCODING:
            raise RuntimeError(
                "Entropy encoder is not active or already finished; call begin_encoder first."
            )
        backend_metadata, payload = self._backend.finish()
        self._coder_metadata = self._serialize_metadata(backend_metadata)
        self._mode = _MODE_FINISHED
        return payload

    def export_coder_metadata(self) -> bytes:
        """Return deterministic coder metadata serialized by :meth:`finish`.

        Returns:
            The serialized coder metadata bytes for the container metadata
            section.

        Raises:
            RuntimeError: If encoding has not been finalized.
        """
        if self._mode != _MODE_FINISHED or self._coder_metadata is None:
            raise RuntimeError("Coder metadata is unavailable; finish an encoding stream first.")
        return self._coder_metadata

    def start_decoder(self, payload: bytes, coder_metadata: bytes) -> None:
        """Reset decoder state and validate metadata before decoding.

        Args:
            payload: Encoded payload bytes returned by :meth:`finish`.
            coder_metadata: Coder metadata bytes returned by
                :meth:`export_coder_metadata`.

        Raises:
            TypeError: If ``payload`` or ``coder_metadata`` is not bytes.
            ValueError: If the metadata is corrupt, truncated, unsupported or
                mismatched with the injected components, or if backend
                metadata validation fails.
        """
        if not isinstance(payload, bytes):
            raise TypeError(f"payload must be bytes; got {type(payload).__name__}.")
        if not isinstance(coder_metadata, bytes):
            raise TypeError(f"coder_metadata must be bytes; got {type(coder_metadata).__name__}.")
        parsed = _parse_coder_metadata(coder_metadata)
        self._validate_decoder_metadata(parsed)
        self._mode = _MODE_IDLE
        self._coder_metadata = None
        self._backend.start_decoder(parsed.backend_metadata, payload)
        if self._bias_correction:
            self._context_model.reset_bias()
        self._mode = _MODE_DECODING

    def decode_residual(
        self,
        reconstructed_image: np.ndarray,
        channel: int,
        row: int,
        col: int,
    ) -> int:
        """Decode the next signed residual using the causal reconstructed buffer.

        Args:
            reconstructed_image: Canonical G -> R -> B reconstructed buffer.
            channel: Channel index in G -> R -> B order.
            row: Raster row of the current subpixel.
            col: Raster column of the current subpixel.

        Returns:
            The signed residual for the positional subpixel.

        Raises:
            RuntimeError: If no decoder stream is active.
        """
        if self._mode != _MODE_DECODING:
            raise RuntimeError("Entropy decoder is not active; call start_decoder first.")
        context = _context_at(self._context_model, reconstructed_image, channel, row, col)
        adjusted = self._decode_adjusted(context)
        raw_residual = self._remove_bias(adjusted, context)
        if self._bias_correction:
            self._context_model.update_bias(raw_residual, context)
        return raw_residual

    def _apply_bias(self, raw_residual: int, context: int) -> int:
        if not self._bias_correction:
            return raw_residual
        return self._context_model.apply_bias(raw_residual, context)

    def _remove_bias(self, adjusted_residual: int, context: int) -> int:
        if not self._bias_correction:
            return adjusted_residual
        return self._context_model.remove_bias(adjusted_residual, context)

    def _encode_adjusted(self, adjusted_residual: int, context: int) -> None:
        if self._mapper_id == ZIGZAG_MAPPER_ID:
            symbol = cast(int, self._mapper.encode(adjusted_residual))
            self._backend.encode_symbol(symbol, context)
            return
        components = cast(_HybridTokenComponents, self._mapper.encode(adjusted_residual))
        token = _require_integer(components.token, "token")
        self._backend.encode_symbol(token, context)
        if token == 0:
            return
        sign = _require_integer(components.sign, "sign")
        mantissa = _require_integer(components.mantissa, "mantissa")
        self._backend.encode_bypass(sign, 1)
        mantissa_bits = token - 1
        if mantissa_bits > 0:
            self._backend.encode_bypass(mantissa, mantissa_bits)

    def _decode_adjusted(self, context: int) -> int:
        if self._mapper_id == ZIGZAG_MAPPER_ID:
            symbol = self._backend.decode_symbol(context)
            return self._mapper.decode(symbol)
        token = self._backend.decode_symbol(context)
        decoder = cast(_HybridTokenDecoder, self._mapper)
        if token == 0:
            return decoder.decode(0, 0, 0)
        sign = self._backend.decode_bypass(1)
        mantissa_bits = token - 1
        mantissa = self._backend.decode_bypass(mantissa_bits) if mantissa_bits > 0 else 0
        return decoder.decode(token, sign, mantissa)

    def _serialize_metadata(self, backend_metadata: bytes) -> bytes:
        metadata = {
            "schema_version": CODER_METADATA_SCHEMA_VERSION,
            "context_model_id": self._context_model_id,
            "context_model_config": {"context_count": self._context_count},
            "mapper_id": self._mapper_id,
            "backend_id": self._backend_id,
            "bias_correction": self._bias_correction,
            "bias_parameters": {"rescale_threshold": BIAS_RESCALE_THRESHOLD},
            "backend_metadata": base64.b64encode(backend_metadata).decode("ascii"),
        }
        return json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def _validate_decoder_metadata(self, parsed: _ParsedCoderMetadata) -> None:
        if parsed.context_model_id != self._context_model_id:
            raise ValueError(
                "Entropy coder metadata context_model_id mismatch: "
                f"got {parsed.context_model_id!r}, expected {self._context_model_id!r}."
            )
        if parsed.context_count != self._context_count:
            raise ValueError(
                "Entropy coder metadata context_count mismatch: "
                f"got {parsed.context_count}, expected {self._context_count}."
            )
        if parsed.mapper_id != self._mapper_id:
            raise ValueError(
                "Entropy coder metadata mapper_id mismatch: "
                f"got {parsed.mapper_id!r}, expected {self._mapper_id!r}."
            )
        if parsed.backend_id != self._backend_id:
            raise ValueError(
                "Entropy coder metadata backend_id mismatch: "
                f"got {parsed.backend_id!r}, expected {self._backend_id!r}."
            )
        if parsed.bias_correction != self._bias_correction:
            raise ValueError(
                "Entropy coder metadata bias_correction mismatch: "
                f"got {parsed.bias_correction}, expected {self._bias_correction}."
            )


def _validate_mapper_id(mapper: ResidualMapper) -> str:
    mapper_id = _read_wire_id(mapper, "mapper_id", "Residual mapper")
    if mapper_id not in SUPPORTED_MAPPER_IDS:
        known = ", ".join(SUPPORTED_MAPPER_IDS)
        raise ValueError(f"Unknown residual mapper ID {mapper_id!r}; known mapper IDs: {known}.")
    return mapper_id


def _validate_context_model_id(context_model: ContextModel) -> str:
    context_model_id = _read_wire_id(context_model, "context_model_id", "Context model")
    if context_model_id not in SUPPORTED_CONTEXT_MODEL_IDS:
        known = ", ".join(SUPPORTED_CONTEXT_MODEL_IDS)
        raise ValueError(
            f"Unknown context model ID {context_model_id!r}; known context model IDs: {known}."
        )
    return context_model_id


def _validate_backend(backend: EntropyBackend) -> tuple[str, str]:
    backend_id = _read_wire_id(backend, "backend_id", "Entropy backend")
    mapper_id = _read_wire_id(backend, "mapper_id", "Entropy backend")
    if backend_id not in SUPPORTED_BACKEND_IDS:
        known = ", ".join(SUPPORTED_BACKEND_IDS)
        raise ValueError(f"Unknown entropy backend ID {backend_id!r}; known backend IDs: {known}.")
    if mapper_id not in SUPPORTED_MAPPER_IDS:
        known = ", ".join(SUPPORTED_MAPPER_IDS)
        raise ValueError(
            f"Entropy backend {backend_id!r} declares unknown mapper ID {mapper_id!r}; "
            f"known mapper IDs: {known}."
        )
    return backend_id, mapper_id


def _validate_compatibility(mapper_id: str, backend_id: str, backend_mapper_id: str) -> None:
    expected = BACKEND_MAPPER_COMPATIBILITY[backend_id]
    if backend_mapper_id != expected:
        raise ValueError(
            f"Entropy backend {backend_id!r} requires mapper_id {expected!r}; "
            f"got {backend_mapper_id!r}."
        )
    if mapper_id != expected:
        raise ValueError(
            f"Injected mapper {mapper_id!r} is incompatible with backend {backend_id!r}; "
            f"expected mapper_id {expected!r}."
        )


def _read_wire_id(component: object, attribute: str, label: str) -> str:
    try:
        value = getattr(component, attribute)
    except AttributeError:
        raise ValueError(f"{label} is missing stable wire ID attribute {attribute!r}.") from None
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"{label} {attribute} must be a non-empty stable wire ID string; got {value!r}."
        )
    return value


def _read_context_count(context_model: ContextModel) -> int:
    try:
        value = context_model.context_count
    except AttributeError:
        raise ValueError("Context model is missing positive integer context_count.") from None
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(  # noqa: TRY004 - invalid injected component is a value error
            f"Context model context_count must be a positive integer; got {value!r}."
        )
    count = int(value)
    if count < 1:
        raise ValueError(f"Context model context_count must be positive; got {count}.")
    return count


def _resolve_bias_correction(
    *,
    bias_correction: bool | None,
    context_model: ContextModel,
) -> bool:
    if bias_correction is not None and not isinstance(bias_correction, bool):
        raise TypeError(
            f"bias_correction must be a boolean or None; got {type(bias_correction).__name__}."
        )
    model_flag = getattr(context_model, "bias_correction_enabled", None)
    if model_flag is not None and not isinstance(model_flag, bool):
        raise ValueError(
            f"Context model bias_correction_enabled must be a boolean; got {model_flag!r}."
        )
    model_enabled = bool(model_flag) if model_flag is not None else False
    if bias_correction is None:
        return model_enabled
    if bias_correction and model_flag is None:
        raise ValueError(
            "Bias correction enabled requires an injected context model exposing "
            "bias_correction_enabled."
        )
    if bias_correction != model_enabled:
        raise ValueError(
            f"bias_correction={bias_correction} does not match injected context model "
            f"bias_correction_enabled={model_enabled}."
        )
    return bias_correction


def _encoder_alphabet_size(*, mapper_id: str, bias_correction: bool) -> int:
    if mapper_id == ZIGZAG_MAPPER_ID and bias_correction:
        # Bias-adjusted 8-bit residuals can span [-510, 510], so zigzag symbols
        # need a wider deterministic alphabet than the raw residual range.
        return 2 * (2 * MAX_RESIDUAL) + 1
    return MAPPER_ALPHABET_SIZES[mapper_id]


def _context_at(
    context_model: ContextModel,
    reconstructed_image: np.ndarray,
    channel: int,
    row: int,
    col: int,
) -> int:
    return context_model.context_at(reconstructed_image, (channel, row, col))


def _require_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
    return int(value)


def _parse_coder_metadata(coder_metadata: bytes) -> _ParsedCoderMetadata:
    try:
        decoded = json.loads(
            coder_metadata.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid entropy coder metadata: not valid JSON.") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid entropy coder metadata: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
            "Invalid entropy coder metadata: expected a JSON object."
        )
    keys = set(decoded)
    if keys != _METADATA_KEYS:
        missing = sorted(_METADATA_KEYS - keys)
        unexpected = sorted(keys - _METADATA_KEYS)
        raise ValueError(
            f"Invalid entropy coder metadata keys: missing={missing}, unexpected={unexpected}."
        )
    _validate_schema_version(decoded["schema_version"])
    context_model_id = _metadata_id(
        decoded["context_model_id"],
        "context_model_id",
        SUPPORTED_CONTEXT_MODEL_IDS,
    )
    context_count = _parse_context_config(decoded["context_model_config"])
    mapper_id = _metadata_id(decoded["mapper_id"], "mapper_id", SUPPORTED_MAPPER_IDS)
    backend_id = _metadata_id(decoded["backend_id"], "backend_id", SUPPORTED_BACKEND_IDS)
    expected_mapper = BACKEND_MAPPER_COMPATIBILITY[backend_id]
    if mapper_id != expected_mapper:
        raise ValueError(
            f"Entropy coder metadata mapper_id {mapper_id!r} is incompatible with "
            f"backend_id {backend_id!r}; expected {expected_mapper!r}."
        )
    bias_correction = _parse_bias_flag(decoded["bias_correction"])
    _parse_bias_parameters(decoded["bias_parameters"])
    backend_metadata = _decode_backend_metadata(decoded["backend_metadata"])
    return _ParsedCoderMetadata(
        context_model_id=context_model_id,
        context_count=context_count,
        mapper_id=mapper_id,
        backend_id=backend_id,
        bias_correction=bias_correction,
        backend_metadata=backend_metadata,
    )


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _validate_schema_version(value: object) -> None:
    if not _is_plain_int(value) or value != CODER_METADATA_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported entropy coder metadata schema_version: {value!r}; "
            f"expected {CODER_METADATA_SCHEMA_VERSION}."
        )


def _metadata_id(value: object, name: str, supported: tuple[str, ...]) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"Invalid entropy coder metadata {name}: expected a non-empty string; got {value!r}."
        )
    if value not in supported:
        known = ", ".join(supported)
        raise ValueError(
            f"Invalid entropy coder metadata {name} {value!r}; supported IDs: {known}."
        )
    return value


def _metadata_object(value: object, name: str, expected_keys: frozenset[str]) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
            f"Invalid entropy coder metadata {name}: expected a JSON object."
        )
    keys = set(value)
    if keys != expected_keys:
        missing = sorted(expected_keys - keys)
        unexpected = sorted(keys - expected_keys)
        raise ValueError(
            f"Invalid entropy coder metadata {name} keys: "
            f"missing={missing}, unexpected={unexpected}."
        )
    return value


def _parse_context_config(value: object) -> int:
    config = _metadata_object(value, "context_model_config", _CONTEXT_CONFIG_KEYS)
    context_count = config["context_count"]
    if not _is_plain_int(context_count):
        raise ValueError(
            "Entropy coder metadata context_model_config.context_count must be a "
            f"positive integer; got {context_count!r}."
        )
    count = int(cast(Integral, context_count))
    if count < 1:
        raise ValueError(
            "Entropy coder metadata context_model_config.context_count must be a "
            f"positive integer; got {count}."
        )
    return count


def _parse_bias_flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
            f"Entropy coder metadata bias_correction must be a boolean; got {value!r}."
        )
    return value


def _parse_bias_parameters(value: object) -> None:
    parameters = _metadata_object(value, "bias_parameters", _BIAS_PARAMETER_KEYS)
    threshold = parameters["rescale_threshold"]
    if not _is_plain_int(threshold) or threshold != BIAS_RESCALE_THRESHOLD:
        raise ValueError(
            "Unsupported entropy coder metadata bias_parameters.rescale_threshold: "
            f"{threshold!r}; expected {BIAS_RESCALE_THRESHOLD}."
        )


def _decode_backend_metadata(value: object) -> bytes:
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
            f"Entropy coder metadata backend_metadata must be a base64 string; got {value!r}."
        )
    try:
        decoded = base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise ValueError(
            "Invalid entropy coder metadata backend_metadata: not valid base64."
        ) from exc
    if base64.b64encode(decoded).decode("ascii") != value:
        raise ValueError("Invalid entropy coder metadata backend_metadata: non-canonical base64.")
    return decoded


def _is_plain_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, Integral)
