"""Leaf wire-contract enums and strict Pydantic edge schemas.

Implements the untrusted-edge validation boundary of C-ADR-0007 and the stable
component-ID wire contract of C-ADR-0003, E-ADR-0004 and E-ADR-0005. This
module is a dependency leaf: it imports no other ``jpg_compress`` modules.
Pydantic v2 strict, frozen, extra-forbidding models validate external JSON,
coder metadata and CLI request data only at schema edges; they are never used
in per-pixel prediction, context or bitstream hot paths. Explicit framing,
length, CRC, checksum, bitstream and sample-range checks remain in their owning
modules.
"""

import base64
import binascii
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

_SAFE_VERSION_BODY: Final = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_SHA256_HEX_BODY: Final = r"[0-9a-f]{64}"
SAFE_VERSION_PATTERN: Final = rf"^(?:{_SAFE_VERSION_BODY})$"
SHA256_HEX_PATTERN: Final = rf"^(?:{_SHA256_HEX_BODY})$"
_PATTERN_DISPLAY_NAMES: Final = {
    SAFE_VERSION_PATTERN: _SAFE_VERSION_BODY,
    SHA256_HEX_PATTERN: _SHA256_HEX_BODY,
}


class PredictorIdType(StrEnum):
    """Stable predictor wire IDs stored in container headers."""

    LOCO_I = "loco_i"
    LINEAR = "linear"
    GBDT = "gbdt"
    MASKED_CNN = "masked_cnn"


class ContextModelIdType(StrEnum):
    """Stable context-model wire IDs stored in coder metadata."""

    SHARED_CAUSAL = "shared_causal"


class MapperIdType(StrEnum):
    """Stable residual-mapper wire IDs stored in coder metadata."""

    ZIGZAG = "zigzag"
    HYBRID_TOKEN = "hybrid_token"  # noqa: S105 - mapper ID, not a secret


class EntropyBackendIdType(StrEnum):
    """Stable entropy-backend wire IDs stored in container/coder metadata."""

    GOLOMB_RICE = "golomb_rice"
    RANGE = "range"
    RANS = "rans"


BACKEND_REQUIRED_MAPPER: Final[Mapping[EntropyBackendIdType, MapperIdType]] = MappingProxyType(
    {
        EntropyBackendIdType.GOLOMB_RICE: MapperIdType.ZIGZAG,
        EntropyBackendIdType.RANGE: MapperIdType.HYBRID_TOKEN,
        EntropyBackendIdType.RANS: MapperIdType.HYBRID_TOKEN,
    }
)


class StrictContractModel(BaseModel):
    """Strict immutable schema base for untrusted JSON/request edges."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class ContextModelConfigSchema(StrictContractModel):
    """Validated ``context_model_config`` object of coder metadata."""

    context_count: int = Field(ge=1)


class BiasParametersSchema(StrictContractModel):
    """Validated ``bias_parameters`` object of coder metadata."""

    rescale_threshold: int = Field(ge=256, le=256)


class CoderMetadataSchema(StrictContractModel):
    """Validated version-1 entropy coder metadata JSON object."""

    schema_version: int = Field(ge=1, le=1)
    context_model_id: ContextModelIdType
    context_model_config: ContextModelConfigSchema
    mapper_id: MapperIdType
    backend_id: EntropyBackendIdType
    bias_correction: bool
    bias_parameters: BiasParametersSchema
    backend_metadata: str

    @field_validator("context_model_id", mode="before")
    @classmethod
    def _coerce_context_model_id(cls, value: object) -> object:
        return _coerce_str_enum(
            value, ContextModelIdType, "entropy coder metadata context_model_id"
        )

    @field_validator("mapper_id", mode="before")
    @classmethod
    def _coerce_mapper_id(cls, value: object) -> object:
        return _coerce_str_enum(value, MapperIdType, "entropy coder metadata mapper_id")

    @field_validator("backend_id", mode="before")
    @classmethod
    def _coerce_backend_id(cls, value: object) -> object:
        return _coerce_str_enum(value, EntropyBackendIdType, "entropy coder metadata backend_id")

    @field_validator("backend_metadata")
    @classmethod
    def _validate_canonical_base64(cls, value: str) -> str:
        try:
            decoded = base64.b64decode(value.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error) as exc:
            raise ValueError(
                "entropy coder metadata backend_metadata is not valid base64."
            ) from exc
        if base64.b64encode(decoded).decode("ascii") != value:
            raise ValueError("entropy coder metadata backend_metadata is non-canonical base64.")
        return value

    @model_validator(mode="after")
    def _validate_backend_mapper_compatibility(self) -> Self:
        expected = BACKEND_REQUIRED_MAPPER[self.backend_id]
        if self.mapper_id is not expected:
            raise ValueError(
                f"Entropy coder metadata mapper_id {self.mapper_id.value!r} is incompatible "
                f"with backend_id {self.backend_id.value!r}; expected {expected.value!r}."
            )
        return self


class GolombRiceMetadataSchema(StrictContractModel):
    """Validated Golomb-Rice backend metadata JSON object."""

    version: int = Field(ge=1, le=1)
    backend_id: EntropyBackendIdType
    mapper_id: MapperIdType
    context_count: int = Field(ge=1)
    alphabet_size: int = Field(ge=1)

    @field_validator("backend_id", mode="before")
    @classmethod
    def _coerce_backend_id(cls, value: object) -> object:
        return _coerce_str_enum(value, EntropyBackendIdType, "Golomb-Rice metadata backend_id")

    @field_validator("mapper_id", mode="before")
    @classmethod
    def _coerce_mapper_id(cls, value: object) -> object:
        return _coerce_str_enum(value, MapperIdType, "Golomb-Rice metadata mapper_id")

    @model_validator(mode="after")
    def _validate_fixed_ids(self) -> Self:
        if self.backend_id is not EntropyBackendIdType.GOLOMB_RICE:
            raise ValueError(
                f"Golomb-Rice metadata backend_id mismatch: {self.backend_id.value!r}."
            )
        if self.mapper_id is not MapperIdType.ZIGZAG:
            raise ValueError(f"Golomb-Rice metadata mapper_id mismatch: {self.mapper_id.value!r}.")
        return self


class ContainerHeaderSchema(StrictContractModel):
    """Validated version-2 container header JSON object."""

    version: int = Field(ge=2, le=2)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    channels: int = Field(ge=3, le=3)
    bit_depth: int = Field(ge=1, le=16)
    predictor: PredictorIdType
    context_model: ContextModelIdType
    entropy: EntropyBackendIdType
    model_id: str | None = Field(default=None, min_length=1)
    model_version: str | None = Field(default=None, pattern=SAFE_VERSION_PATTERN)
    model_hash: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)
    coder_metadata_length: int = Field(ge=0)
    payload_length: int = Field(ge=0)
    crc32: int = Field(ge=0, le=0xFFFFFFFF)
    extra: dict[str, object] | None = None

    @field_validator("predictor", mode="before")
    @classmethod
    def _coerce_predictor(cls, value: object) -> object:
        return _coerce_str_enum(value, PredictorIdType, "container predictor")

    @field_validator("context_model", mode="before")
    @classmethod
    def _coerce_context_model(cls, value: object) -> object:
        return _coerce_str_enum(value, ContextModelIdType, "container context_model")

    @field_validator("entropy", mode="before")
    @classmethod
    def _coerce_entropy(cls, value: object) -> object:
        return _coerce_str_enum(value, EntropyBackendIdType, "container entropy")

    @field_validator("extra", mode="before")
    @classmethod
    def _validate_extra(cls, value: object) -> dict[str, object] | None:
        return _validate_extra_json(value)

    @model_validator(mode="after")
    def _validate_model_reference(self) -> Self:
        model_fields = (
            ("model_id", self.model_id),
            ("model_version", self.model_version),
            ("model_hash", self.model_hash),
        )
        if self.predictor is PredictorIdType.LOCO_I:
            for name, value in model_fields:
                if value is not None:
                    raise ValueError(
                        f"Predictor {self.predictor.value!r} must not have a model reference; "
                        f"header field {name!r} must be absent or null, got {value!r}."
                    )
            return self
        missing_name = next((name for name, value in model_fields if value is None), None)
        if missing_name is not None:
            raise ValueError(
                f"Predictor {self.predictor.value!r} requires a complete model reference "
                "(model_id, model_version, model_hash); "
                f"missing or null {missing_name}."
            )
        if self.model_id != self.predictor.value:
            raise ValueError(
                f"Model reference model_id {self.model_id!r} does not match "
                f"predictor {self.predictor.value!r}."
            )
        return self


class ModelBundleChannelSchema(StrictContractModel):
    """Future per-channel artifact metadata entry (loading owned by T-0012)."""

    filename: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_HEX_PATTERN)


class ModelBundleMetadataSchema(StrictContractModel):
    """Typed schema reserved for the future model-bundle metadata contract.

    Artifact layout, checksum recomputation and loading/validation behavior
    remain owned by T-0012; this schema only fixes the external field shape.
    """

    schema_version: Literal[1]
    predictor: PredictorIdType
    version: str = Field(pattern=SAFE_VERSION_PATTERN)
    channels: dict[str, ModelBundleChannelSchema]
    bundle_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    libraries: dict[str, str]
    dataset_files: list[str]
    seed: int
    split: dict[str, object]
    tuning: dict[str, object]
    quantization: dict[str, object]
    feature_contract_version: str = Field(min_length=1)
    architecture: dict[str, object]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _reject_non_integer_schema_version(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(  # noqa: TRY004 - corrupt metadata is a value error at this boundary
                "schema_version must be the integer 1."
            )
        return value

    @field_validator("predictor", mode="before")
    @classmethod
    def _coerce_predictor(cls, value: object) -> object:
        return _coerce_str_enum(value, PredictorIdType, "model metadata predictor")

    @model_validator(mode="after")
    def _validate_bundle_identity(self) -> Self:
        if self.predictor is PredictorIdType.LOCO_I:
            raise ValueError("Model bundle predictor must be an ML predictor ID, not 'loco_i'.")
        if set(self.channels) != {"G", "R", "B"}:
            raise ValueError("Model bundle metadata channels must contain exactly G, R and B.")
        return self


class CompressRequest(StrictContractModel):
    """Validated CLI ``compress`` request."""

    input: Path
    output: Path
    predictor: PredictorIdType
    entropy: EntropyBackendIdType
    model_path: Path | None = None

    @field_validator("predictor", mode="before")
    @classmethod
    def _coerce_predictor(cls, value: object) -> object:
        return _coerce_str_enum(value, PredictorIdType, "compress predictor")

    @field_validator("entropy", mode="before")
    @classmethod
    def _coerce_entropy(cls, value: object) -> object:
        return _coerce_str_enum(value, EntropyBackendIdType, "compress entropy")


class DecompressRequest(StrictContractModel):
    """Validated CLI ``decompress`` request."""

    input: Path
    output: Path


class BenchmarkRequest(StrictContractModel):
    """Validated CLI/benchmark request with positive optional limit."""

    folder: Path
    out: Path
    limit: int | None = Field(default=None, gt=0)


def format_validation_error(error: ValidationError) -> str:
    """Render Pydantic errors as a compact single-line domain context string."""
    parts: list[str] = []
    for item in error.errors(include_url=False):
        location = ".".join(str(part) for part in item["loc"]) or "<root>"
        message = item["msg"]
        for anchored, display in _PATTERN_DISPLAY_NAMES.items():
            message = message.replace(anchored, display)
        parts.append(f"{location}: {message}")
    return "; ".join(parts)


def _coerce_str_enum[EnumT: StrEnum](
    value: object,
    enum_type: type[EnumT],
    label: str,
) -> object:
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid {label}: expected a non-empty string; got {value!r}.")
    try:
        return enum_type(value)
    except ValueError:
        known = ", ".join(member.value for member in enum_type)
        raise ValueError(f"Unknown {label} ID {value!r}; known IDs: {known}.") from None


def _validate_extra_json(value: object) -> dict[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
            "Container header field 'extra' must be a JSON object or null; "
            f"got {type(value).__name__}."
        )
    validated: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
                f"Container header extra keys must be strings; got {type(key).__name__}."
            )
        _validate_json_value(item, f"extra.{key}")
        validated[key] = item
    return validated


def _validate_json_value(value: object, path: str) -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
            f"Container header {path} must not contain floating-point values."
        )
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(  # noqa: TRY004 - corrupt header is a value error at this boundary
                    f"Container header {path} keys must be strings; got {type(key).__name__}."
                )
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"Container header {path} has unsupported JSON type {type(value).__name__}.")
