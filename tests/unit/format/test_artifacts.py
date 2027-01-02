import json
import re
import subprocess
import sys
import types
from dataclasses import FrozenInstanceError
from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast

import pytest

from jpg_compress import models
from jpg_compress.contracts import (
    ModelBundleChannelSchema,
    ModelBundleMetadataSchema,
    PredictorIdType,
)
from jpg_compress.format import (
    LoadedModelBundle,
    ModelArtifactError,
    bundle_directory,
    compute_bundle_hash,
    load_bundle,
    load_model_bundle,
    load_referenced_bundle,
    read_metadata,
    resolve_referenced_bundle,
    save_channel_artifact,
    validate_bundle,
    validate_metadata,
    validate_model_reference,
    write_metadata,
)
from jpg_compress.format.artifacts import (
    CHANNEL_ORDER,
    DEFAULT_VERSION,
    METADATA_FILENAME,
    MISSING_TORCH_MESSAGE,
    MODEL_METHOD_IDS,
    REQUIRED_LIBRARIES,
    SCHEMA_VERSION,
    bundle_metadata_path,
    channel_extension,
    channel_filename,
    channel_path,
    load_channel_artifact,
    parse_metadata_bytes,
    read_channel_artifact,
    serialize_metadata,
    validate_channel,
    validate_library_dependencies,
    validate_method_id,
    validate_version,
    write_bundle_metadata,
    write_channel_artifact,
)
from tests.factories import (
    DEFAULT_SEED,
    build_channel_artifacts,
    build_container_header,
    build_model_bundle,
    build_model_metadata,
    canonical_json_bytes as factory_canonical_json_bytes,
    compute_bundle_hash as factory_compute_bundle_hash,
    sha256_hex,
)

HAS_TORCH = find_spec("torch") is not None
TORCH_SKIP_REASON = (
    "torch is not installed; run `uv sync --group models` to enable masked_cnn tests"
)


def _channel_entries(metadata: dict[str, object]) -> dict[str, dict[str, str]]:
    return cast(dict[str, dict[str, str]], metadata["channels"])


def _write_saved_bundle(
    models_root: Path,
    method: str,
    objects: dict[str, object],
    *,
    version: str = DEFAULT_VERSION,
) -> tuple[Path, ModelBundleMetadataSchema]:
    bundle_dir = bundle_directory(models_root, method, version)
    for channel in CHANNEL_ORDER:
        save_channel_artifact(bundle_dir, channel, method, objects[channel])
    artifacts = {
        channel: channel_path(bundle_dir, channel, method).read_bytes() for channel in CHANNEL_ORDER
    }
    metadata = validate_metadata(
        build_model_metadata(method=method, version=version, channel_artifacts=artifacts)
    )
    write_bundle_metadata(bundle_dir, metadata)
    return bundle_dir, metadata


@pytest.mark.parametrize(
    ("method", "extension"),
    [("linear", "joblib"), ("gbdt", "joblib"), ("masked_cnn", "pt")],
    ids=["linear", "gbdt", "masked-cnn"],
)
def test_bundle_layout_resolves_canonical_paths_for_all_methods_passes(
    tmp_path: Path, method: str, extension: str
) -> None:
    models_root = tmp_path / "models"
    bundle_dir = models_root / method / DEFAULT_VERSION

    assert frozenset({"linear", "gbdt", "masked_cnn"}) == MODEL_METHOD_IDS
    assert DEFAULT_VERSION == "v1"
    assert validate_method_id(method) == method
    assert validate_method_id(PredictorIdType(method)) == method
    assert channel_extension(method) == f".{extension}"
    assert bundle_directory(models_root, method) == bundle_dir
    assert bundle_directory(models_root, PredictorIdType(method), "v2.1") == (
        models_root / method / "v2.1"
    )
    assert bundle_metadata_path(bundle_dir) == bundle_dir / METADATA_FILENAME
    assert METADATA_FILENAME == "metadata.json"
    for channel in CHANNEL_ORDER:
        assert validate_channel(channel) == channel
        assert channel_filename(channel, method) == f"{channel}.{extension}"
        assert channel_path(bundle_dir, channel, method) == bundle_dir / f"{channel}.{extension}"


@pytest.mark.parametrize("version", ["v1", "v1.2-final", "2026_01"], ids=["v1", "semver", "date"])
def test_validate_version_accepts_safe_components_passes(version: str) -> None:
    assert validate_version(version) == version


@pytest.mark.parametrize(
    "method",
    ["loco_i", "bogus", "../linear", "linear/v1", "linear\\v1", "", "Linear"],
    ids=["baseline", "unknown", "parent-traversal", "slash", "backslash", "empty", "case"],
)
def test_bundle_layout_rejects_unsupported_or_unsafe_methods_fails(
    tmp_path: Path, method: str
) -> None:
    with pytest.raises(ModelArtifactError, match="Unsupported model method ID"):
        bundle_directory(tmp_path, method)


@pytest.mark.parametrize(
    ("version", "fragment"),
    [
        ("", "must be a non-empty string"),
        (".", "Unsafe model bundle version"),
        ("..", "Unsafe model bundle version"),
        ("../v1", "Unsafe model bundle version"),
        ("v1/../x", "Unsafe model bundle version"),
        ("v1/x", "Unsafe model bundle version"),
        ("v1\\x", "Unsafe model bundle version"),
        ("v1\x00x", "Unsafe model bundle version"),
        ("-v1", "Unsafe model bundle version"),
        (".v1", "Unsafe model bundle version"),
        ("v1 v2", "Unsafe model bundle version"),
        ("v1\n", "Unsafe model bundle version"),
    ],
    ids=[
        "empty",
        "dot",
        "dotdot",
        "parent-traversal",
        "nested-traversal",
        "slash",
        "backslash",
        "nul-byte",
        "leading-dash",
        "leading-dot",
        "whitespace",
        "newline",
    ],
)
def test_validate_version_and_layout_reject_unsafe_or_traversal_values_fails(
    tmp_path: Path, version: str, fragment: str
) -> None:
    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        validate_version(version)
    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        bundle_directory(tmp_path, "linear", version)


@pytest.mark.parametrize(
    "channel",
    ["X", "g", "r", "GB", "", "G/R"],
    ids=["unknown", "lowercase-g", "lowercase-r", "two-letter", "empty", "separator"],
)
def test_validate_channel_rejects_non_bundle_channel_names_fails(channel: str) -> None:
    with pytest.raises(ModelArtifactError, match="Unsupported model bundle channel"):
        validate_channel(channel)


@pytest.mark.parametrize(
    "method", ["linear", "gbdt", "masked_cnn"], ids=["linear", "gbdt", "masked-cnn"]
)
def test_model_bundle_metadata_exposes_required_provenance_fields_passes(method: str) -> None:
    artifacts = build_channel_artifacts(method=method)
    raw_metadata = build_model_metadata(method=method, channel_artifacts=artifacts)

    validated = validate_metadata(raw_metadata)

    assert set(ModelBundleMetadataSchema.model_fields) == {
        "schema_version",
        "predictor",
        "version",
        "channels",
        "bundle_hash",
        "libraries",
        "dataset_files",
        "seed",
        "split",
        "tuning",
        "quantization",
        "feature_contract_version",
        "architecture",
    }
    assert validated.schema_version == SCHEMA_VERSION == 1
    assert validated.predictor.value == method
    assert validated.version == DEFAULT_VERSION == "v1"
    assert set(validated.channels) == set(CHANNEL_ORDER)
    for channel in CHANNEL_ORDER:
        entry = validated.channels[channel]
        assert isinstance(entry, ModelBundleChannelSchema)
        assert entry.filename == channel_filename(channel, method)
        assert entry.sha256 == sha256_hex(artifacts[channel])
        assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256) is not None
    for library in REQUIRED_LIBRARIES[method]:
        assert isinstance(validated.libraries[library], str)
        assert validated.libraries[library].strip()
    assert validated.dataset_files == ["01.png"]
    assert validated.seed == DEFAULT_SEED == 42
    assert validated.split["rule"] == "per_image_pixels"
    assert validated.split["seed"] == DEFAULT_SEED
    assert "selected_hyperparameters" in validated.tuning
    assert "grid_results" in validated.tuning
    assert "validation_metrics" in validated.tuning
    assert isinstance(validated.quantization, dict)
    assert validated.quantization["format"]
    assert validated.feature_contract_version == "v1"
    assert validated.architecture == {"type": method}
    assert validated.bundle_hash == raw_metadata["bundle_hash"]
    assert re.fullmatch(r"[0-9a-f]{64}", validated.bundle_hash) is not None


def test_models_module_reexports_single_metadata_schema_and_aliases_passes(tmp_path: Path) -> None:
    metadata = validate_metadata(build_model_metadata())
    path = tmp_path / "metadata.json"

    assert models.ModelBundleMetadataSchema is ModelBundleMetadataSchema
    assert models.ModelMetadata is ModelBundleMetadataSchema
    assert models.ModelBundleChannelSchema is ModelBundleChannelSchema
    assert models.save_metadata is write_metadata
    assert models.load_metadata is read_metadata

    models.save_metadata(path, metadata)
    assert path.read_bytes() == serialize_metadata(metadata)
    assert models.load_metadata(path) == metadata


def test_metadata_canonical_serialization_is_deterministic_byte_for_byte_passes() -> None:
    raw_metadata = build_model_metadata(method="linear")
    reordered = dict(reversed(list(raw_metadata.items())))
    reordered["channels"] = dict(reversed(list(_channel_entries(raw_metadata).items())))
    validated = validate_metadata(raw_metadata)
    reordered_validated = validate_metadata(reordered)

    first = serialize_metadata(validated)
    second = serialize_metadata(validated)
    third = serialize_metadata(reordered_validated)

    assert first == second == third
    assert first == factory_canonical_json_bytes(validated.model_dump(mode="json"))
    assert json.loads(first.decode("utf-8")) == raw_metadata
    assert first.isascii()


def test_bundle_hash_matches_recomputation_and_changes_with_artifacts_or_identity_passes() -> None:
    artifacts = build_channel_artifacts(method="linear", seed=DEFAULT_SEED)
    metadata = build_model_metadata(method="linear", channel_artifacts=artifacts)
    entries = _channel_entries(metadata)
    validated = validate_metadata(metadata)
    expected = factory_compute_bundle_hash(
        method="linear", version="v1", schema_version=1, channels=entries
    )

    assert validated.bundle_hash == expected
    assert (
        compute_bundle_hash(method="linear", version="v1", schema_version=1, channels=entries)
        == expected
    )
    reversed_entries = dict(reversed(list(entries.items())))
    assert (
        compute_bundle_hash(
            method="linear", version="v1", schema_version=1, channels=reversed_entries
        )
        == expected
    )

    other_artifacts = build_channel_artifacts(method="linear", seed=DEFAULT_SEED + 1)
    other_entries = _channel_entries(
        build_model_metadata(method="linear", channel_artifacts=other_artifacts)
    )
    changed_channel = {channel: dict(entry) for channel, entry in entries.items()}
    changed_channel["G"]["sha256"] = sha256_hex(b"modified-G")
    changed_hashes = {
        "artifacts": compute_bundle_hash(
            method="linear", version="v1", schema_version=1, channels=other_entries
        ),
        "channel": compute_bundle_hash(
            method="linear", version="v1", schema_version=1, channels=changed_channel
        ),
        "method": compute_bundle_hash(
            method="gbdt", version="v1", schema_version=1, channels=entries
        ),
        "version": compute_bundle_hash(
            method="linear", version="v2", schema_version=1, channels=entries
        ),
        "schema": compute_bundle_hash(
            method="linear", version="v1", schema_version=2, channels=entries
        ),
    }
    assert all(digest != expected for digest in changed_hashes.values())
    assert len(set(changed_hashes.values())) == len(changed_hashes)


def test_compute_bundle_hash_rejects_wrong_channel_sets_fails() -> None:
    entries = _channel_entries(build_model_metadata())

    with pytest.raises(ModelArtifactError, match="must contain exactly G, R and B"):
        compute_bundle_hash(
            method="linear",
            version="v1",
            schema_version=1,
            channels={"G": entries["G"], "R": entries["R"]},
        )


@pytest.mark.parametrize(
    ("case", "fragment"),
    [
        ("missing-channel", "channels must contain exactly G, R and B"),
        ("extra-channel", "channels must contain exactly G, R and B"),
        ("unknown-channel-name", "channels must contain exactly G, R and B"),
        ("swapped-filename", "does not match expected safe filename"),
        ("unsafe-filename", "does not match expected safe filename"),
    ],
    ids=[
        "missing-channel",
        "extra-channel",
        "unknown-channel-name",
        "swapped-filename",
        "unsafe-filename",
    ],
)
def test_validate_metadata_rejects_wrong_channel_names_and_sets_fails(
    case: str, fragment: str
) -> None:
    base = build_model_metadata()
    channels = {channel: dict(entry) for channel, entry in _channel_entries(base).items()}
    if case == "missing-channel":
        override = {"G": channels["G"], "R": channels["R"]}
    elif case == "extra-channel":
        override = channels | {"X": {"filename": "X.joblib", "sha256": "a" * 64}}
    elif case == "unknown-channel-name":
        override = {"G": channels["G"], "R": channels["R"], "X": channels["B"]}
    elif case == "swapped-filename":
        override = {
            "G": channels["G"] | {"filename": "R.joblib"},
            "R": channels["R"] | {"filename": "G.joblib"},
            "B": channels["B"],
        }
    else:
        override = {
            "G": channels["G"] | {"filename": "../G.joblib"},
            "R": channels["R"],
            "B": channels["B"],
        }
    metadata = build_model_metadata(overrides={"channels": override})

    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        validate_metadata(metadata)


def test_validate_metadata_rejects_unsafe_version_path_fails() -> None:
    metadata = build_model_metadata(version="../v1")

    with pytest.raises(ModelArtifactError, match="Invalid model bundle metadata"):
        validate_metadata(metadata)


@pytest.mark.parametrize(
    ("mismatch", "fragment"),
    [
        ("channel_hash", "Channel artifact checksum mismatch for G (G.joblib)"),
        ("missing_channel", "missing required file(s): R.joblib"),
        ("extra_channel", "unexpected/extraneous file(s): X.joblib"),
        ("bundle_hash", "Model bundle hash mismatch"),
        ("schema_version", "Unsupported model bundle metadata schema_version"),
        ("library_version", "Model bundle library version mismatch for 'joblib'"),
    ],
    ids=[
        "channel-hash",
        "missing-channel",
        "extra-channel",
        "bundle-hash",
        "schema-version",
        "library-version",
    ],
)
def test_validate_bundle_rejects_factory_mismatch_variants_fails(
    tmp_path: Path, mismatch: str, fragment: str
) -> None:
    bundle_dir = build_model_bundle(tmp_path, mismatch=mismatch)

    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        validate_bundle(bundle_dir)


def test_validate_bundle_rejects_method_directory_mismatch_fails(tmp_path: Path) -> None:
    bundle_dir = build_model_bundle(tmp_path, method="gbdt", version="v1")
    target = tmp_path / "linear" / "v1"
    target.parent.mkdir(parents=True)
    bundle_dir.rename(target)

    with pytest.raises(ModelArtifactError, match="Model bundle method mismatch"):
        validate_bundle(target)


def test_validate_bundle_rejects_version_directory_mismatch_fails(tmp_path: Path) -> None:
    bundle_dir = build_model_bundle(tmp_path, method="linear", version="v2")
    target = tmp_path / "linear" / "v1"
    bundle_dir.rename(target)

    with pytest.raises(ModelArtifactError, match="Model bundle version mismatch"):
        validate_bundle(target)


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        (b"{", "Malformed JSON in model bundle metadata"),
        (b"not json", "Malformed JSON in model bundle metadata"),
        (b"[]", "expected a JSON object"),
        (b"\xff\xfe", "Invalid UTF-8 in metadata.json"),
        (
            b'{"schema_version":1,"schema_version":1}',
            "Duplicate JSON key 'schema_version'",
        ),
        (b'{"schema_version":NaN}', "Invalid JSON constant in model bundle metadata"),
    ],
    ids=[
        "truncated",
        "garbage",
        "non-object",
        "invalid-utf8",
        "duplicate-key",
        "nan-constant",
    ],
)
def test_parse_metadata_rejects_malformed_json_fails(raw: bytes, fragment: str) -> None:
    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        parse_metadata_bytes(raw)


@pytest.mark.parametrize(
    ("schema_version", "fragment"),
    [
        (2, "expected 1, got 2"),
        (999, "expected 1, got 999"),
        ("1", "expected integer 1, got '1'"),
        (True, "expected integer 1, got True"),
    ],
    ids=["version-2", "version-999", "string", "bool"],
)
def test_parse_metadata_rejects_unsupported_schema_versions_fails(
    schema_version: object, fragment: str
) -> None:
    metadata = build_model_metadata(overrides={"schema_version": schema_version})
    raw = factory_canonical_json_bytes(metadata)

    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        parse_metadata_bytes(raw)


def test_parse_metadata_rejects_missing_schema_version_fails() -> None:
    metadata = build_model_metadata()
    del metadata["schema_version"]
    raw = factory_canonical_json_bytes(metadata)

    with pytest.raises(ModelArtifactError, match=re.escape("expected integer 1, got None")):
        parse_metadata_bytes(raw)


@pytest.mark.parametrize(
    ("method", "libraries", "fragment"),
    [
        (
            "linear",
            {"joblib": "1.6.0"},
            "missing required library metadata: numpy, scikit-learn",
        ),
        (
            "masked_cnn",
            {"numpy": "2.6.0"},
            "missing required library metadata: torch",
        ),
        (
            "linear",
            {"joblib": "", "numpy": "2.6.0", "scikit-learn": "1.9.1"},
            "must be a non-empty string",
        ),
    ],
    ids=["missing-linear-libraries", "missing-torch-library", "empty-library-version"],
)
def test_validate_bundle_rejects_absent_or_blank_library_metadata_fails(
    tmp_path: Path, method: str, libraries: dict[str, str], fragment: str
) -> None:
    bundle_dir = build_model_bundle(
        tmp_path, method=method, metadata_overrides={"libraries": libraries}
    )

    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        validate_bundle(bundle_dir, check_libraries=False)


def test_validate_library_dependencies_rejects_missing_installed_library_fails(mocker) -> None:
    metadata = validate_metadata(build_model_metadata(method="linear"))
    mocker.patch(
        "jpg_compress.format.artifacts.installed_distribution_version",
        side_effect=PackageNotFoundError("joblib"),
    )

    with pytest.raises(
        ModelArtifactError,
        match=re.escape("Required library 'joblib' for model method 'linear' is not installed."),
    ):
        validate_library_dependencies(metadata)


def test_validate_library_dependencies_reports_missing_torch_with_models_group_hint_fails(
    mocker,
) -> None:
    metadata = validate_metadata(build_model_metadata(method="masked_cnn"))

    def _installed_version(name: str) -> str:
        if name == "torch":
            raise PackageNotFoundError(name)
        return "2.6.0"

    mocker.patch(
        "jpg_compress.format.artifacts.installed_distribution_version",
        side_effect=_installed_version,
    )

    with pytest.raises(ModelArtifactError, match=re.escape(MISSING_TORCH_MESSAGE)) as exc_info:
        validate_library_dependencies(metadata)
    assert "uv sync --group models" in str(exc_info.value)


@pytest.mark.parametrize(
    "method", ["linear", "gbdt", "masked_cnn"], ids=["linear", "gbdt", "masked-cnn"]
)
def test_validate_bundle_accepts_factory_bundle_without_deserializing_passes(
    tmp_path: Path, mocker, method: str
) -> None:
    bundle_dir = build_model_bundle(tmp_path, method=method)
    deserialize = mocker.patch("jpg_compress.format.artifacts._deserialize_channel")

    metadata = validate_bundle(bundle_dir, check_libraries=False)

    assert metadata.predictor.value == method
    deserialize.assert_not_called()


def test_failed_validation_prevents_channel_deserialization_fails(tmp_path: Path, mocker) -> None:
    bundle_dir = build_model_bundle(tmp_path, mismatch="channel_hash")
    deserialize = mocker.patch("jpg_compress.format.artifacts._deserialize_channel")

    with pytest.raises(ModelArtifactError, match="Channel artifact checksum mismatch"):
        load_bundle(bundle_dir)

    deserialize.assert_not_called()


@pytest.mark.parametrize("method", ["linear", "gbdt"], ids=["linear", "gbdt"])
def test_joblib_channel_artifact_write_read_roundtrip_preserves_equality_passes(
    tmp_path: Path, method: str
) -> None:
    extension = channel_extension(method).lstrip(".")
    path = tmp_path / f"G.{extension}"
    payload = {"weights": [1, -2, 3], "bias": 7, "label": method}

    write_channel_artifact(path, method, payload)

    assert read_channel_artifact(path, method) == payload


@pytest.mark.parametrize("method", ["linear", "gbdt"], ids=["linear", "gbdt"])
def test_joblib_bundle_save_validate_load_roundtrip_preserves_object_equality_passes(
    tmp_path: Path, method: str
) -> None:
    objects: dict[str, object] = {
        "G": {"weights": [1, 2], "bias": 3},
        "R": {"weights": [4, 5], "bias": 6},
        "B": {"weights": [7, 8], "bias": 9},
    }

    bundle_dir, metadata = _write_saved_bundle(tmp_path, method, objects)
    validated = validate_bundle(bundle_dir)
    loaded = load_bundle(bundle_dir)
    loaded_from_root = load_model_bundle(tmp_path, method, expected_hash=metadata.bundle_hash)

    assert validated == metadata
    assert loaded.method == method
    assert loaded.version == "v1"
    assert loaded.bundle_hash == metadata.bundle_hash
    assert loaded.bundle_dir == bundle_dir
    assert loaded.metadata == metadata
    for channel in CHANNEL_ORDER:
        assert loaded.channel(channel) == objects[channel]
        assert loaded_from_root.channel(channel) == objects[channel]


def test_torch_artifact_helpers_call_save_and_load_with_weights_only_passes(
    tmp_path: Path, mocker
) -> None:
    path = tmp_path / "G.pt"
    sentinel = object()
    fake_torch = types.SimpleNamespace(
        save=mocker.MagicMock(),
        load=mocker.MagicMock(return_value=sentinel),
    )
    import_torch = mocker.patch(
        "jpg_compress.format.artifacts.import_module",
        return_value=fake_torch,
    )
    payload = {"state": [1, 2, 3]}

    write_channel_artifact(path, "masked_cnn", payload)
    path.write_bytes(b"placeholder")
    loaded = read_channel_artifact(path, "masked_cnn")

    assert import_torch.call_count == 2
    assert all(call.args == ("torch",) for call in import_torch.call_args_list)
    fake_torch.save.assert_called_once_with(payload, path)
    fake_torch.load.assert_called_once_with(path, weights_only=True)
    assert loaded is sentinel


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_torch_channel_artifact_roundtrip_preserves_tiny_state_passes(
    tmp_path: Path,
) -> None:
    torch = cast(Any, import_module("torch"))

    state = {
        "weights": torch.tensor([[1, -2], [3, -4]], dtype=torch.int16),
        "bias": torch.tensor([5, -6], dtype=torch.int32),
    }
    bundle_dir = tmp_path / "masked_cnn" / "v1"

    path = save_channel_artifact(bundle_dir, "G", "masked_cnn", state)
    loaded = load_channel_artifact(bundle_dir, "G", "masked_cnn")

    assert path == bundle_dir / "G.pt"
    assert isinstance(loaded, dict)
    assert torch.equal(loaded["weights"], state["weights"])
    assert torch.equal(loaded["bias"], state["bias"])
    assert loaded["weights"].dtype is torch.int16


@pytest.mark.parametrize("operation", ["write", "read"], ids=["write", "read"])
def test_missing_torch_channel_operations_raise_models_group_hint_fails(
    tmp_path: Path, mocker, operation: str
) -> None:
    mocker.patch(
        "jpg_compress.format.artifacts.import_module",
        side_effect=ModuleNotFoundError("No module named 'torch'", name="torch"),
    )
    path = tmp_path / "G.pt"

    if operation == "read":
        path.write_bytes(b"placeholder")
        with pytest.raises(ModelArtifactError, match=re.escape(MISSING_TORCH_MESSAGE)) as exc_info:
            read_channel_artifact(path, "masked_cnn")
    else:
        with pytest.raises(ModelArtifactError, match=re.escape(MISSING_TORCH_MESSAGE)) as exc_info:
            write_channel_artifact(path, "masked_cnn", {"state": [1]})
    assert "uv sync --group models" in str(exc_info.value)


def test_default_package_imports_do_not_require_torch_passes() -> None:
    script = (
        "import importlib, sys\n"
        "class Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('blocked torch', name=fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "for name in ('jpg_compress', 'jpg_compress.models', 'jpg_compress.format', "
        "'jpg_compress.format.artifacts'):\n"
        "    importlib.import_module(name)\n"
        "loaded = [name for name in sys.modules "
        "if name == 'torch' or name.startswith('torch.')]\n"
        "print('ok' if not loaded else ','.join(loaded))\n"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_container_model_reference_resolves_and_loads_matching_bundle_passes(
    tmp_path: Path,
) -> None:
    objects: dict[str, object] = {
        "G": {"bias": 1},
        "R": {"bias": 2},
        "B": {"bias": 3},
    }
    bundle_dir, metadata = _write_saved_bundle(tmp_path, "linear", objects)
    header = build_container_header(
        predictor=PredictorIdType.LINEAR,
        model_id="linear",
        model_version="v1",
        model_hash=metadata.bundle_hash,
    )
    model_id = cast(str, header.model_id)
    model_version = cast(str, header.model_version)
    model_hash = cast(str, header.model_hash)

    resolved = resolve_referenced_bundle(
        tmp_path,
        method=model_id,
        version=model_version,
        bundle_hash=model_hash,
    )
    loaded = load_referenced_bundle(
        tmp_path,
        method=model_id,
        version=model_version,
        bundle_hash=model_hash,
    )

    assert resolved == bundle_dir
    assert loaded.method == "linear"
    assert loaded.version == model_version
    assert loaded.bundle_hash == model_hash == metadata.bundle_hash
    for channel in CHANNEL_ORDER:
        assert loaded.channel(channel) == objects[channel]


@pytest.mark.parametrize(
    ("field", "bad_value", "fragment"),
    [
        ("method", "gbdt", "Model reference method mismatch"),
        ("version", "v2", "Model reference version mismatch"),
        ("bundle_hash", "0" * 64, "Model reference bundle hash mismatch"),
    ],
    ids=["method", "version", "hash"],
)
def test_validate_model_reference_rejects_mismatches_fails(
    field: str, bad_value: str, fragment: str
) -> None:
    metadata = validate_metadata(build_model_metadata(method="linear"))
    reference = {
        "method": "linear",
        "version": "v1",
        "bundle_hash": metadata.bundle_hash,
    }
    reference[field] = bad_value

    with pytest.raises(ModelArtifactError, match=re.escape(fragment)):
        validate_model_reference(
            metadata,
            method=reference["method"],
            version=reference["version"],
            bundle_hash=reference["bundle_hash"],
        )


def test_resolve_referenced_bundle_rejects_mismatched_hash_reference_fails(
    tmp_path: Path,
) -> None:
    build_model_bundle(tmp_path, method="linear", version="v1")

    with pytest.raises(
        ModelArtifactError, match="Model bundle hash mismatch for expected reference"
    ):
        resolve_referenced_bundle(
            tmp_path,
            method="linear",
            version="v1",
            bundle_hash="0" * 64,
        )


def test_loaded_model_bundle_state_is_immutable_and_needs_no_further_files_passes(
    tmp_path: Path,
) -> None:
    objects: dict[str, object] = {
        "G": {"channel": "G"},
        "R": {"channel": "R"},
        "B": {"channel": "B"},
    }
    bundle_dir, metadata = _write_saved_bundle(tmp_path, "linear", objects)
    loaded = load_bundle(bundle_dir)
    for path in bundle_dir.iterdir():
        path.unlink()
    bundle_dir.rmdir()

    assert loaded.method == "linear"
    for channel in CHANNEL_ORDER:
        assert loaded.channel(channel) == objects[channel]
    mapping = cast(Any, loaded.channels)
    with pytest.raises(TypeError):
        mapping["G"] = objects["R"]
    with pytest.raises(FrozenInstanceError):
        cast(Any, loaded).version = "v2"
    with pytest.raises(ModelArtifactError, match="Unsupported model bundle channel"):
        loaded.channel("X")

    incomplete = LoadedModelBundle(
        predictor=PredictorIdType.LINEAR,
        version="v1",
        bundle_hash=metadata.bundle_hash,
        bundle_dir=bundle_dir,
        metadata=metadata,
        channels={"G": objects["G"]},
    )
    with pytest.raises(ModelArtifactError, match="missing channel 'R'"):
        incomplete.channel("R")
