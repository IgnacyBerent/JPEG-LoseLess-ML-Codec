"""Consolidated model artifact metadata and bundle API (C-ADR-0003, C-ADR-0004, C-ADR-0006, P-ADR-0001, P-ADR-0005).

Re-exports the single model bundle metadata schema and artifact helpers from
:mod:`jpg_compress.format.artifacts`; no duplicate metadata contract lives here.
"""

from jpg_compress.contracts import ModelBundleChannelSchema, ModelBundleMetadataSchema
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    METADATA_FILENAME,
    MODEL_METHOD_IDS,
    ModelArtifactError,
    bundle_directory,
    compute_bundle_hash,
    load_bundle,
    load_model_bundle,
    load_referenced_bundle,
    read_metadata,
    validate_bundle,
    validate_metadata,
    validate_model_reference,
    write_metadata,
)

ModelMetadata = ModelBundleMetadataSchema
save_metadata = write_metadata
load_metadata = read_metadata

__all__ = [
    "DEFAULT_VERSION",
    "METADATA_FILENAME",
    "MODEL_METHOD_IDS",
    "ModelArtifactError",
    "ModelBundleChannelSchema",
    "ModelBundleMetadataSchema",
    "ModelMetadata",
    "bundle_directory",
    "compute_bundle_hash",
    "load_bundle",
    "load_metadata",
    "load_model_bundle",
    "load_referenced_bundle",
    "read_metadata",
    "save_metadata",
    "validate_bundle",
    "validate_metadata",
    "validate_model_reference",
    "write_metadata",
]
