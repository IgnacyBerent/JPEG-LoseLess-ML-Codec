"""Per-channel model artifact bundle layout, metadata, checksums and loading.

Implements the artifact layout, metadata provenance, deterministic canonical JSON,
checksum/bundle-hash validation and library-native serialization boundaries of
C-ADR-0003, C-ADR-0004 and C-ADR-0006, with per-channel bundles of P-ADR-0001
and P-ADR-0005. The model loader validates metadata, all three channel
artifacts, hashes, schema version and library versions before deserializing;
loaded immutable bundle state is injected by the composition root.
"""

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as installed_distribution_version
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Final, cast

import joblib  # type: ignore[import-untyped]
from pydantic import ValidationError

from jpg_compress.contracts import (
    SAFE_VERSION_PATTERN,
    SHA256_HEX_PATTERN,
    ModelBundleChannelSchema,
    ModelBundleMetadataSchema,
    PredictorIdType,
    format_validation_error,
)

MODELS_DIR_NAME: Final = "models"
METADATA_FILENAME: Final = "metadata.json"
SCHEMA_VERSION: Final = 1
DEFAULT_VERSION: Final = "v1"
CHANNEL_ORDER: Final = ("G", "R", "B")
MODEL_METHOD_IDS: Final = frozenset({"linear", "gbdt", "masked_cnn"})
METHOD_EXTENSIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "linear": ".joblib",
        "gbdt": ".joblib",
        "masked_cnn": ".pt",
    }
)
REQUIRED_LIBRARIES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "linear": ("joblib", "numpy", "scikit-learn"),
        "gbdt": ("joblib", "numpy", "scikit-learn"),
        "masked_cnn": ("numpy", "torch"),
    }
)
MINIMUM_LIBRARY_RELEASES: Final[Mapping[str, tuple[int, ...]]] = MappingProxyType(
    {
        "joblib": (1, 6, 0),
        "numpy": (2, 6, 0),
        "scikit-learn": (1, 9, 1),
        "torch": (2, 14, 1),
    }
)
MISSING_TORCH_MESSAGE: Final = (
    "PyTorch is required to read or write masked_cnn artifacts; "
    "install the optional models group with `uv sync --group models`."
)

_RELEASE_PATTERN: Final = re.compile(r"^(\d+(?:\.\d+)*)")

type MetadataInput = ModelBundleMetadataSchema | Mapping[str, object] | Path
type ChannelDigestInput = ModelBundleChannelSchema | Mapping[str, object]


class ModelArtifactError(ValueError):
    """Validation or loading failure at the model artifact boundary.

    Carries the specific validation reason in ``reason`` (also the message).
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class _DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


@dataclass(frozen=True, slots=True)
class LoadedModelBundle:
    """Validated, immutable G/R/B model bundle injected at the composition root.

    Loaded channel artifacts are exposed through an immutable ``channels``
    mapping; predictors hold this state without performing file or model I/O
    (C-ADR-0001, C-ADR-0006, P-ADR-0005).
    """

    predictor: PredictorIdType
    version: str
    bundle_hash: str
    bundle_dir: Path
    metadata: ModelBundleMetadataSchema
    channels: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "channels", MappingProxyType(dict(self.channels)))

    @property
    def method(self) -> str:
        """Return the stable predictor method ID of the loaded bundle."""
        return self.predictor.value

    def channel(self, channel: str) -> object:
        """Return the loaded channel artifact for ``G``, ``R`` or ``B``."""
        validate_channel(channel)
        if channel not in self.channels:
            raise ModelArtifactError(f"Loaded model bundle is missing channel {channel!r}.")
        return self.channels[channel]


def validate_method_id(method: str | PredictorIdType) -> str:
    """Validate and normalize a stable ML predictor method ID."""
    if isinstance(method, PredictorIdType):
        value = method.value
    elif isinstance(method, str):
        value = method
    else:
        raise ModelArtifactError(
            f"Model method ID must be a string or PredictorIdType; got {type(method).__name__}."
        )
    if value not in MODEL_METHOD_IDS:
        known = ", ".join(sorted(MODEL_METHOD_IDS))
        raise ModelArtifactError(f"Unsupported model method ID {value!r}; expected one of {known}.")
    return value


def validate_version(version: str) -> str:
    """Validate a safe non-empty bundle version path component."""
    if not isinstance(version, str) or not version:
        raise ModelArtifactError("Model bundle version must be a non-empty string.")
    if (
        version in {".", ".."}
        or "/" in version
        or "\\" in version
        or "\x00" in version
        or re.fullmatch(SAFE_VERSION_PATTERN, version) is None
    ):
        raise ModelArtifactError(
            f"Unsafe model bundle version {version!r}: version must be a single safe path "
            "component without separators or traversal segments."
        )
    return version


def validate_channel(channel: str) -> str:
    """Validate a channel name in the fixed G -> R -> B bundle order."""
    if not isinstance(channel, str) or channel not in CHANNEL_ORDER:
        raise ModelArtifactError(
            f"Unsupported model bundle channel {channel!r}; expected one of {CHANNEL_ORDER}."
        )
    return channel


def channel_extension(method: str | PredictorIdType) -> str:
    """Return the serializer file extension (including dot) for ``method``."""
    value = validate_method_id(method)
    return METHOD_EXTENSIONS[value]


def channel_filename(channel: str, method: str | PredictorIdType) -> str:
    """Return the canonical channel artifact filename for ``method``."""
    channel_value = validate_channel(channel)
    method_value = validate_method_id(method)
    return f"{channel_value}{METHOD_EXTENSIONS[method_value]}"


def bundle_directory(
    models_root: Path,
    method: str | PredictorIdType,
    version: str = DEFAULT_VERSION,
) -> Path:
    """Resolve the canonical ``models/<method>/<version>/`` bundle directory."""
    if not isinstance(models_root, Path):
        raise TypeError(f"models_root must be a pathlib.Path; got {type(models_root).__name__}.")
    method_value = validate_method_id(method)
    version_value = validate_version(version)
    return models_root / method_value / version_value


def channel_path(
    bundle_dir: Path,
    channel: str,
    method: str | PredictorIdType,
) -> Path:
    """Return the canonical artifact path for one channel inside a bundle dir."""
    if not isinstance(bundle_dir, Path):
        raise TypeError(f"bundle_dir must be a pathlib.Path; got {type(bundle_dir).__name__}.")
    return bundle_dir / channel_filename(channel, method)


def bundle_metadata_path(bundle_dir: Path) -> Path:
    """Return the ``metadata.json`` path inside ``bundle_dir``."""
    if not isinstance(bundle_dir, Path):
        raise TypeError(f"bundle_dir must be a pathlib.Path; got {type(bundle_dir).__name__}.")
    return bundle_dir / METADATA_FILENAME


def canonical_json_bytes(value: object) -> bytes:
    """Serialize ``value`` as deterministic compact UTF-8 JSON bytes."""
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ModelArtifactError(
            f"Model artifact metadata is not canonical JSON serializable: {exc}."
        ) from exc
    return text.encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``data``."""
    if not isinstance(data, bytes):
        raise TypeError(f"data must be bytes; got {type(data).__name__}.")
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Read a file and return its lowercase hexadecimal SHA-256 digest."""
    if not isinstance(path, Path):
        raise TypeError(f"path must be a pathlib.Path; got {type(path).__name__}.")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ModelArtifactError(
            f"Artifact file is missing or unreadable at {path}: {exc}."
        ) from exc
    return sha256_bytes(data)


def compute_bundle_hash(
    *,
    method: str | PredictorIdType,
    version: str,
    schema_version: int,
    channels: Mapping[str, ChannelDigestInput],
) -> str:
    """Compute the deterministic bundle content hash.

    The hash is SHA-256 over canonical JSON of ``schema_version``, ``predictor``
    (method ID), ``version`` and all channel SHA-256 digests, matching the
    container model-reference content hash of C-ADR-0003.
    """
    method_value = validate_method_id(method)
    version_value = validate_version(version)
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ModelArtifactError("Model bundle schema_version must be an integer.")
    if not isinstance(channels, Mapping):
        raise ModelArtifactError("Model bundle channels must be a mapping.")
    if set(channels) != set(CHANNEL_ORDER):
        raise ModelArtifactError(
            "Model bundle hash input channels must contain exactly G, R and B."
        )
    digests = {
        channel: _extract_channel_digest(channels[channel], channel)
        for channel in sorted(CHANNEL_ORDER)
    }
    identity = {
        "schema_version": schema_version,
        "predictor": method_value,
        "version": version_value,
        "channels": digests,
    }
    return sha256_bytes(canonical_json_bytes(identity))


def validate_metadata(metadata: MetadataInput) -> ModelBundleMetadataSchema:
    """Validate bundle metadata schema, identity fields and bundle hash."""
    if isinstance(metadata, ModelBundleMetadataSchema):
        return _validate_metadata_semantics(metadata)
    if isinstance(metadata, Mapping):
        return parse_metadata_bytes(canonical_json_bytes(metadata), source="metadata mapping")
    if isinstance(metadata, Path):
        return read_metadata(metadata)
    raise TypeError(
        "metadata must be ModelBundleMetadataSchema, a mapping or a pathlib.Path; "
        f"got {type(metadata).__name__}."
    )


def parse_metadata_bytes(
    data: bytes, *, source: str = METADATA_FILENAME
) -> ModelBundleMetadataSchema:
    """Parse and validate raw ``metadata.json`` bytes."""
    if not isinstance(data, bytes):
        raise TypeError(f"metadata bytes must be bytes; got {type(data).__name__}.")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ModelArtifactError(f"Invalid UTF-8 in {source}: {exc}.") from exc
    parsed = _parse_json_object(text, source)
    _validate_schema_version_declaration(parsed, source)
    try:
        schema = ModelBundleMetadataSchema.model_validate_json(text)
    except ValidationError as exc:
        raise ModelArtifactError(
            f"Invalid model bundle metadata in {source}: {format_validation_error(exc)}."
        ) from exc
    return _validate_metadata_semantics(schema)


def serialize_metadata(metadata: ModelBundleMetadataSchema) -> bytes:
    """Validate and serialize metadata as canonical deterministic JSON bytes."""
    validated = validate_metadata(metadata)
    return canonical_json_bytes(validated.model_dump(mode="json"))


def write_metadata(path: Path, metadata: ModelBundleMetadataSchema) -> None:
    """Validate and write canonical metadata bytes to ``path``."""
    if not isinstance(path, Path):
        raise TypeError(f"path must be a pathlib.Path; got {type(path).__name__}.")
    data = serialize_metadata(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_bytes(data)
    except OSError as exc:
        raise ModelArtifactError(f"Failed to write model metadata at {path}: {exc}.") from exc


def write_bundle_metadata(bundle_dir: Path, metadata: ModelBundleMetadataSchema) -> Path:
    """Write canonical ``metadata.json`` inside ``bundle_dir`` and return its path."""
    path = bundle_metadata_path(bundle_dir)
    write_metadata(path, metadata)
    return path


def read_metadata(path: Path) -> ModelBundleMetadataSchema:
    """Read and validate bundle metadata without deserializing channel artifacts."""
    if not isinstance(path, Path):
        raise TypeError(f"path must be a pathlib.Path; got {type(path).__name__}.")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ModelArtifactError(
            f"Model metadata file is missing or unreadable at {path}: {exc}."
        ) from exc
    return parse_metadata_bytes(data, source=str(path))


def validate_library_dependencies(
    metadata: ModelBundleMetadataSchema,
    *,
    check_installed: bool = True,
) -> None:
    """Validate required library declarations and installed version compatibility."""
    validated = validate_metadata(metadata)
    method = validated.predictor.value
    declared_libraries = validated.libraries
    required = REQUIRED_LIBRARIES[method]
    missing = [name for name in required if name not in declared_libraries]
    if missing:
        raise ModelArtifactError(
            f"Model bundle metadata for method {method!r} is missing required library "
            f"metadata: {', '.join(missing)}."
        )
    for name in required:
        value = declared_libraries[name]
        if not isinstance(value, str) or not value.strip():
            raise ModelArtifactError(
                f"Model bundle metadata library version for {name!r} must be a non-empty string."
            )
    if not check_installed:
        return
    for name in required:
        installed = _installed_library_version(name, method)
        declared = declared_libraries[name]
        minimum = MINIMUM_LIBRARY_RELEASES[name]
        if not _versions_compatible(declared, installed, minimum):
            raise ModelArtifactError(
                f"Model bundle library version mismatch for {name!r}: metadata declares "
                f"{declared!r}, installed version is {installed!r}."
            )


def validate_model_reference(
    metadata: MetadataInput,
    *,
    method: str | PredictorIdType,
    version: str,
    bundle_hash: str,
) -> ModelBundleMetadataSchema:
    """Validate that metadata matches a container model reference."""
    validated = validate_metadata(metadata)
    expected_method = validate_method_id(method)
    expected_version = validate_version(version)
    if validated.predictor.value != expected_method:
        raise ModelArtifactError(
            f"Model reference method mismatch: expected {expected_method!r}, "
            f"bundle metadata declares {validated.predictor.value!r}."
        )
    if validated.version != expected_version:
        raise ModelArtifactError(
            f"Model reference version mismatch: expected {expected_version!r}, "
            f"bundle metadata declares {validated.version!r}."
        )
    if validated.bundle_hash != bundle_hash:
        raise ModelArtifactError(
            "Model reference bundle hash mismatch: expected "
            f"{bundle_hash!r}, bundle metadata declares {validated.bundle_hash!r}."
        )
    return validated


def validate_bundle(
    bundle_dir: Path,
    *,
    expected_method: str | PredictorIdType | None = None,
    expected_version: str | None = None,
    expected_hash: str | None = None,
    check_libraries: bool = True,
) -> ModelBundleMetadataSchema:
    """Validate a bundle directory, metadata, channel set, checksums and libraries.

    Performs no channel deserialization; returns the validated metadata schema.
    """
    if not isinstance(bundle_dir, Path):
        raise TypeError(f"bundle_dir must be a pathlib.Path; got {type(bundle_dir).__name__}.")
    if not bundle_dir.is_dir():
        raise ModelArtifactError(f"Model bundle directory does not exist: {bundle_dir}.")
    metadata_file = bundle_metadata_path(bundle_dir)
    if metadata_file.is_symlink():
        raise ModelArtifactError(
            f"Model bundle metadata file must not be a symbolic link: {metadata_file}."
        )
    if not metadata_file.is_file():
        raise ModelArtifactError(
            f"Model bundle directory is missing required file {METADATA_FILENAME!r}: {bundle_dir}."
        )
    metadata = read_metadata(metadata_file)
    _validate_directory_identity(bundle_dir, metadata)
    if expected_method is not None:
        validate_model_reference(
            metadata,
            method=expected_method,
            version=metadata.version,
            bundle_hash=metadata.bundle_hash,
        )
    if expected_version is not None:
        validate_model_reference(
            metadata,
            method=metadata.predictor,
            version=expected_version,
            bundle_hash=metadata.bundle_hash,
        )
    if expected_hash is not None and metadata.bundle_hash != expected_hash:
        raise ModelArtifactError(
            f"Model bundle hash mismatch for expected reference: expected {expected_hash!r}, "
            f"metadata declares {metadata.bundle_hash!r}."
        )
    _validate_bundle_files(bundle_dir, metadata)
    if check_libraries:
        validate_library_dependencies(metadata, check_installed=True)
    return metadata


def load_bundle(
    bundle_dir: Path,
    *,
    expected_method: str | PredictorIdType | None = None,
    expected_version: str | None = None,
    expected_hash: str | None = None,
    check_libraries: bool = True,
) -> LoadedModelBundle:
    """Validate and deserialize an explicit per-channel bundle directory."""
    metadata = validate_bundle(
        bundle_dir,
        expected_method=expected_method,
        expected_version=expected_version,
        expected_hash=expected_hash,
        check_libraries=check_libraries,
    )
    method = metadata.predictor.value
    loaded: dict[str, object] = {}
    for channel in CHANNEL_ORDER:
        artifact_path = bundle_dir / metadata.channels[channel].filename
        loaded[channel] = _deserialize_channel(artifact_path, method)
    return LoadedModelBundle(
        predictor=metadata.predictor,
        version=metadata.version,
        bundle_hash=metadata.bundle_hash,
        bundle_dir=bundle_dir,
        metadata=metadata,
        channels=loaded,
    )


def load_model_bundle(
    models_root: Path,
    method: str | PredictorIdType,
    version: str = DEFAULT_VERSION,
    *,
    expected_hash: str | None = None,
    check_libraries: bool = True,
) -> LoadedModelBundle:
    """Validate and load ``models/<method>/<version>/`` under ``models_root``."""
    method_value = validate_method_id(method)
    bundle_dir = bundle_directory(models_root, method_value, version)
    return load_bundle(
        bundle_dir,
        expected_method=method_value,
        expected_version=version,
        expected_hash=expected_hash,
        check_libraries=check_libraries,
    )


def resolve_referenced_bundle(
    models_root: Path,
    *,
    method: str | PredictorIdType,
    version: str,
    bundle_hash: str,
) -> Path:
    """Validate a container model reference and return its bundle directory."""
    method_value = validate_method_id(method)
    bundle_dir = bundle_directory(models_root, method_value, version)
    metadata = validate_bundle(
        bundle_dir,
        expected_method=method_value,
        expected_version=version,
        expected_hash=bundle_hash,
    )
    validate_model_reference(
        metadata,
        method=method_value,
        version=version,
        bundle_hash=bundle_hash,
    )
    return bundle_dir


def load_referenced_bundle(
    models_root: Path,
    *,
    method: str | PredictorIdType,
    version: str,
    bundle_hash: str,
) -> LoadedModelBundle:
    """Validate a container model reference and load the matching bundle."""
    method_value = validate_method_id(method)
    bundle_dir = bundle_directory(models_root, method_value, version)
    return load_bundle(
        bundle_dir,
        expected_method=method_value,
        expected_version=version,
        expected_hash=bundle_hash,
    )


def write_channel_artifact(path: Path, method: str | PredictorIdType, artifact: object) -> None:
    """Serialize one channel artifact using the library-native serializer."""
    if not isinstance(path, Path):
        raise TypeError(f"path must be a pathlib.Path; got {type(path).__name__}.")
    method_value = validate_method_id(method)
    path.parent.mkdir(parents=True, exist_ok=True)
    if method_value == "masked_cnn":
        _save_torch_artifact(path, artifact)
        return
    try:
        joblib.dump(artifact, path)
    except Exception as exc:
        raise ModelArtifactError(
            f"Failed to serialize joblib channel artifact at {path}: {exc}."
        ) from exc


def read_channel_artifact(path: Path, method: str | PredictorIdType) -> object:
    """Deserialize one channel artifact using the library-native loader."""
    if not isinstance(path, Path):
        raise TypeError(f"path must be a pathlib.Path; got {type(path).__name__}.")
    method_value = validate_method_id(method)
    if not path.is_file():
        raise ModelArtifactError(f"Channel artifact file is missing or not a file: {path}.")
    return _deserialize_channel(path, method_value)


def save_channel_artifact(
    bundle_dir: Path,
    channel: str,
    method: str | PredictorIdType,
    artifact: object,
) -> Path:
    """Write a channel artifact into the canonical bundle path."""
    path = channel_path(bundle_dir, channel, method)
    write_channel_artifact(path, method, artifact)
    return path


def load_channel_artifact(
    bundle_dir: Path,
    channel: str,
    method: str | PredictorIdType,
) -> object:
    """Read a channel artifact from the canonical bundle path."""
    path = channel_path(bundle_dir, channel, method)
    return read_channel_artifact(path, method)


def _parse_json_object(text: str, source: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except _DuplicateKeyError as exc:
        raise ModelArtifactError(
            f"Duplicate JSON key {exc.key!r} in model bundle metadata {source}."
        ) from None
    except json.JSONDecodeError as exc:
        raise ModelArtifactError(
            f"Malformed JSON in model bundle metadata {source}: {exc.msg}."
        ) from exc
    except ValueError as exc:
        raise ModelArtifactError(
            f"Invalid JSON constant in model bundle metadata {source}: {exc}."
        ) from exc
    if not isinstance(parsed, dict):
        raise ModelArtifactError(
            f"Invalid model bundle metadata in {source}: expected a JSON object."
        )
    return parsed


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(key)
        result[key] = value
    return result


def _reject_json_constant(token: str) -> object:
    raise ValueError(token)


def _validate_schema_version_declaration(parsed: Mapping[str, object], source: str) -> None:
    raw_version = parsed.get("schema_version")
    if isinstance(raw_version, bool) or not isinstance(raw_version, int):
        raise ModelArtifactError(
            f"Unsupported model bundle metadata schema_version in {source}: "
            f"expected integer {SCHEMA_VERSION}, got {raw_version!r}."
        )
    if raw_version != SCHEMA_VERSION:
        raise ModelArtifactError(
            f"Unsupported model bundle metadata schema_version in {source}: "
            f"expected {SCHEMA_VERSION}, got {raw_version}."
        )


def _extract_channel_digest(entry: ChannelDigestInput, channel: str) -> str:
    if isinstance(entry, ModelBundleChannelSchema):
        digest: object = entry.sha256
    elif isinstance(entry, Mapping):
        digest = entry.get("sha256")
    else:
        digest = None
    if not isinstance(digest, str) or re.fullmatch(SHA256_HEX_PATTERN, digest) is None:
        raise ModelArtifactError(
            f"Model bundle channel {channel!r} must provide a lowercase SHA-256 hex digest."
        )
    return digest


def _validate_metadata_semantics(
    metadata: ModelBundleMetadataSchema,
) -> ModelBundleMetadataSchema:
    method = validate_method_id(metadata.predictor)
    validate_version(metadata.version)
    expected_filenames = {channel: channel_filename(channel, method) for channel in CHANNEL_ORDER}
    if set(metadata.channels) != set(CHANNEL_ORDER):
        raise ModelArtifactError("Model bundle metadata channels must contain exactly G, R and B.")
    for channel in CHANNEL_ORDER:
        entry = metadata.channels[channel]
        expected = expected_filenames[channel]
        if entry.filename != expected:
            raise ModelArtifactError(
                f"Model bundle channel {channel!r} filename {entry.filename!r} does not match "
                f"expected safe filename {expected!r} for method {method!r}."
            )
    recomputed = compute_bundle_hash(
        method=method,
        version=metadata.version,
        schema_version=metadata.schema_version,
        channels=metadata.channels,
    )
    if metadata.bundle_hash != recomputed:
        raise ModelArtifactError(
            f"Model bundle hash mismatch: metadata declares {metadata.bundle_hash}, "
            f"recomputed {recomputed}."
        )
    _validate_declared_libraries(metadata, method)
    return metadata


def _validate_declared_libraries(metadata: ModelBundleMetadataSchema, method: str) -> None:
    required = REQUIRED_LIBRARIES[method]
    missing = [name for name in required if name not in metadata.libraries]
    if missing:
        raise ModelArtifactError(
            f"Model bundle metadata for method {method!r} is missing required library "
            f"metadata: {', '.join(missing)}."
        )
    for name in required:
        value = metadata.libraries[name]
        if not isinstance(value, str) or not value.strip():
            raise ModelArtifactError(
                f"Model bundle metadata library version for {name!r} must be a non-empty string."
            )


def _validate_directory_identity(
    bundle_dir: Path,
    metadata: ModelBundleMetadataSchema,
) -> None:
    parent_name = bundle_dir.parent.name
    if parent_name not in MODEL_METHOD_IDS:
        return
    if metadata.predictor.value != parent_name:
        raise ModelArtifactError(
            f"Model bundle method mismatch: directory {bundle_dir} is under method "
            f"{parent_name!r}, metadata declares {metadata.predictor.value!r}."
        )
    if metadata.version != bundle_dir.name:
        raise ModelArtifactError(
            f"Model bundle version mismatch: directory {bundle_dir} names version "
            f"{bundle_dir.name!r}, metadata declares {metadata.version!r}."
        )


def _validate_bundle_files(bundle_dir: Path, metadata: ModelBundleMetadataSchema) -> None:
    expected_files = {metadata.channels[channel].filename for channel in CHANNEL_ORDER} | {
        METADATA_FILENAME
    }
    try:
        entries = list(bundle_dir.iterdir())
    except OSError as exc:
        raise ModelArtifactError(
            f"Failed to inspect model bundle directory {bundle_dir}: {exc}."
        ) from exc
    actual_names = {entry.name for entry in entries}
    missing = sorted(expected_files - actual_names)
    if missing:
        raise ModelArtifactError(
            f"Model bundle directory {bundle_dir} is missing required file(s): "
            f"{', '.join(missing)}."
        )
    extra = sorted(actual_names - expected_files)
    if extra:
        raise ModelArtifactError(
            f"Model bundle directory {bundle_dir} contains unexpected/extraneous file(s): "
            f"{', '.join(extra)}."
        )
    for name in sorted(expected_files):
        entry = bundle_dir / name
        if entry.is_symlink():
            raise ModelArtifactError(f"Model bundle file must not be a symbolic link: {entry}.")
        if not entry.is_file():
            raise ModelArtifactError(f"Model bundle entry is not a regular file: {entry}.")
    actual_digests: dict[str, str] = {}
    for channel in CHANNEL_ORDER:
        filename = metadata.channels[channel].filename
        artifact_path = bundle_dir / filename
        try:
            data = artifact_path.read_bytes()
        except OSError as exc:
            raise ModelArtifactError(
                f"Channel artifact {filename!r} is missing or unreadable in {bundle_dir}: {exc}."
            ) from exc
        actual_digest = sha256_bytes(data)
        expected_digest = metadata.channels[channel].sha256
        if actual_digest != expected_digest:
            raise ModelArtifactError(
                f"Channel artifact checksum mismatch for {channel} ({filename}): "
                f"metadata declares {expected_digest}, computed {actual_digest}."
            )
        actual_digests[channel] = actual_digest
    recomputed = compute_bundle_hash(
        method=metadata.predictor,
        version=metadata.version,
        schema_version=metadata.schema_version,
        channels={channel: {"sha256": actual_digests[channel]} for channel in CHANNEL_ORDER},
    )
    if recomputed != metadata.bundle_hash:
        raise ModelArtifactError(
            f"Model bundle hash mismatch for {bundle_dir}: metadata declares "
            f"{metadata.bundle_hash}, recomputed from channel artifacts {recomputed}."
        )


def _installed_library_version(name: str, method: str) -> str:
    try:
        return installed_distribution_version(name)
    except PackageNotFoundError as exc:
        if name == "torch":
            raise ModelArtifactError(MISSING_TORCH_MESSAGE) from exc
        raise ModelArtifactError(
            f"Required library {name!r} for model method {method!r} is not installed."
        ) from exc


def _versions_compatible(
    declared: str,
    installed: str,
    minimum: tuple[int, ...],
) -> bool:
    declared_match = _RELEASE_PATTERN.match(declared.strip())
    installed_match = _RELEASE_PATTERN.match(installed.strip())
    if declared_match is None or installed_match is None:
        return declared.strip() == installed.strip()
    declared_release = tuple(int(part) for part in declared_match.group(1).split("."))
    installed_release = tuple(int(part) for part in installed_match.group(1).split("."))
    width = max(len(declared_release), len(installed_release), len(minimum))
    declared_padded = declared_release + (0,) * (width - len(declared_release))
    installed_padded = installed_release + (0,) * (width - len(installed_release))
    minimum_padded = minimum + (0,) * (width - len(minimum))
    if declared_padded < minimum_padded or installed_padded < minimum_padded:
        return False
    if declared_padded == installed_padded:
        return True
    if declared_release[0] != installed_release[0]:
        return False
    return installed_padded > declared_padded


def _deserialize_channel(path: Path, method: str) -> object:
    if method == "masked_cnn":
        return _load_torch_artifact(path)
    try:
        return cast("object", joblib.load(path))
    except Exception as exc:
        raise ModelArtifactError(
            f"Failed to deserialize joblib channel artifact at {path}: {exc}."
        ) from exc


def _save_torch_artifact(path: Path, artifact: object) -> None:
    torch = _import_torch()
    save = cast("Callable[[object, Path], object]", torch.save)
    try:
        save(artifact, path)
    except Exception as exc:
        raise ModelArtifactError(
            f"Failed to serialize PyTorch channel artifact at {path}: {exc}."
        ) from exc


def _load_torch_artifact(path: Path) -> object:
    torch = _import_torch()
    load = cast("Callable[..., object]", torch.load)
    try:
        return load(path, weights_only=True)
    except Exception as exc:
        raise ModelArtifactError(
            f"Failed to deserialize PyTorch channel artifact at {path}: {exc}."
        ) from exc


def _import_torch() -> ModuleType:
    try:
        return import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name == "torch" or (exc.name is not None and exc.name.startswith("torch.")):
            raise ModelArtifactError(MISSING_TORCH_MESSAGE) from exc
        raise
    except ImportError as exc:
        raise ModelArtifactError(MISSING_TORCH_MESSAGE) from exc


resolve_bundle_directory = bundle_directory
ModelBundleError = ModelArtifactError

__all__ = [
    "CHANNEL_ORDER",
    "DEFAULT_VERSION",
    "METADATA_FILENAME",
    "MISSING_TORCH_MESSAGE",
    "MODELS_DIR_NAME",
    "MODEL_METHOD_IDS",
    "REQUIRED_LIBRARIES",
    "SCHEMA_VERSION",
    "LoadedModelBundle",
    "ModelArtifactError",
    "ModelBundleChannelSchema",
    "ModelBundleError",
    "ModelBundleMetadataSchema",
    "bundle_directory",
    "bundle_metadata_path",
    "canonical_json_bytes",
    "channel_extension",
    "channel_filename",
    "channel_path",
    "compute_bundle_hash",
    "load_bundle",
    "load_channel_artifact",
    "load_model_bundle",
    "load_referenced_bundle",
    "parse_metadata_bytes",
    "read_channel_artifact",
    "read_metadata",
    "resolve_bundle_directory",
    "resolve_referenced_bundle",
    "save_channel_artifact",
    "serialize_metadata",
    "sha256_bytes",
    "sha256_file",
    "validate_bundle",
    "validate_channel",
    "validate_library_dependencies",
    "validate_metadata",
    "validate_method_id",
    "validate_model_reference",
    "validate_version",
    "write_bundle_metadata",
    "write_channel_artifact",
    "write_metadata",
]
