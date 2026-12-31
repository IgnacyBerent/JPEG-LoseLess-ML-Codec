"""Deterministic model-bundle metadata and artifact factories.

Bundles follow the per-channel layout ``models/<method>/<version>/`` of
P-ADR-0005 with metadata, SHA-256 channel checksums, a bundle content hash and
C-ADR-0006 provenance fields. Default channel artifacts are deterministic fake
bytes so tests can exercise hashing and validation without training models.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np

from tests.factories.helpers import (
    DEFAULT_SEED,
    canonical_json_bytes,
    make_rng,
    sha256_hex,
)
from tests.factories.images import CHANNEL_ORDER

_METHOD_EXTENSIONS: Final = {
    "linear": "joblib",
    "gbdt": "joblib",
    "masked_cnn": "pt",
}
_METHOD_LIBRARIES: Final = {
    "linear": {
        "joblib": "1.6.0",
        "numpy": "2.6.0",
        "scikit-learn": "1.9.1",
    },
    "gbdt": {
        "joblib": "1.6.0",
        "numpy": "2.6.0",
        "scikit-learn": "1.9.1",
    },
    "masked_cnn": {
        "numpy": "2.6.0",
        "torch": "2.14.1",
    },
}
_METHOD_QUANTIZATION: Final = {
    "linear": {"format": "q16.16", "fractional_bits": 16},
    "gbdt": {"format": "q8", "fractional_bits": 8},
    "masked_cnn": {"format": "int16", "bits": 16},
}
_MISMATCHES: Final = (
    "channel_hash",
    "bundle_hash",
    "missing_channel",
    "extra_channel",
    "schema_version",
    "library_version",
)


def build_channel_artifacts(
    *,
    method: str = "linear",
    seed: int = DEFAULT_SEED,
) -> dict[str, bytes]:
    """Build deterministic fake G, R and B artifact bytes for ``method``."""
    if method not in _METHOD_EXTENSIONS:
        raise ValueError(f"Unknown model method: {method}.")

    rng = make_rng(seed)
    artifacts: dict[str, bytes] = {}
    for channel in CHANNEL_ORDER:
        body = rng.integers(0, 256, size=24, dtype=np.int64).astype(np.uint8).tobytes()
        artifacts[channel] = f"FAKE-{method}-{channel}:".encode("ascii") + body
    return artifacts


def compute_bundle_hash(
    *,
    method: str,
    version: str,
    schema_version: int,
    channels: Mapping[str, Mapping[str, object]],
) -> str:
    """Hash the canonical identity and per-channel SHA-256 values."""
    identity = {
        "schema_version": schema_version,
        "predictor": method,
        "version": version,
        "channels": {name: channels[name]["sha256"] for name in sorted(channels)},
    }
    return sha256_hex(canonical_json_bytes(identity))


def build_model_metadata(
    *,
    method: str = "linear",
    version: str = "v1",
    channel_artifacts: Mapping[str, bytes] | None = None,
    schema_version: int = 1,
    overrides: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build valid bundle metadata and derive checksums from artifact bytes."""
    if method not in _METHOD_EXTENSIONS:
        raise ValueError(f"Unknown model method: {method}.")

    artifacts = (
        build_channel_artifacts(method=method)
        if channel_artifacts is None
        else dict(channel_artifacts)
    )
    if set(artifacts) != set(CHANNEL_ORDER):
        raise ValueError("Channel artifacts must contain exactly G, R and B.")

    extension = _METHOD_EXTENSIONS[method]
    channel_entries: dict[str, dict[str, str]] = {
        channel: {
            "filename": f"{channel}.{extension}",
            "sha256": sha256_hex(artifacts[channel]),
        }
        for channel in CHANNEL_ORDER
    }
    metadata: dict[str, object] = {
        "schema_version": schema_version,
        "predictor": method,
        "version": version,
        "channels": channel_entries,
        "bundle_hash": compute_bundle_hash(
            method=method,
            version=version,
            schema_version=schema_version,
            channels=channel_entries,
        ),
        "libraries": dict(_METHOD_LIBRARIES[method]),
        "dataset_files": ["01.png"],
        "seed": DEFAULT_SEED,
        "split": {
            "rule": "per_image_pixels",
            "train_fraction": 0.9,
            "validation_fraction": 0.1,
            "seed": DEFAULT_SEED,
        },
        "tuning": {
            "selected_hyperparameters": {},
            "grid_results": [],
            "validation_metrics": {},
        },
        "quantization": dict(_METHOD_QUANTIZATION[method]),
        "feature_contract_version": "v1",
        "architecture": {"type": method},
    }
    if overrides is not None:
        metadata.update(overrides)
    return metadata


def build_model_bundle(
    models_root: Path,
    *,
    method: str = "linear",
    version: str = "v1",
    seed: int = DEFAULT_SEED,
    artifacts: Mapping[str, bytes] | None = None,
    metadata_overrides: Mapping[str, object] | None = None,
    mismatch: str | None = None,
) -> Path:
    """Write a deterministic bundle tree and return its directory path.

    ``mismatch`` writes a known-invalid variant: ``channel_hash``,
    ``bundle_hash``, ``missing_channel``, ``extra_channel``,
    ``schema_version`` or ``library_version``.
    """
    if method not in _METHOD_EXTENSIONS:
        raise ValueError(f"Unknown model method: {method}.")
    if mismatch is not None and mismatch not in _MISMATCHES:
        raise ValueError(f"Unknown mismatch variant: {mismatch}.")

    channel_artifacts = (
        build_channel_artifacts(method=method, seed=seed) if artifacts is None else dict(artifacts)
    )
    metadata = build_model_metadata(
        method=method,
        version=version,
        channel_artifacts=channel_artifacts,
        overrides=metadata_overrides,
    )
    if mismatch == "bundle_hash":
        metadata["bundle_hash"] = "0" * 64
    elif mismatch == "schema_version":
        metadata["schema_version"] = 999
    elif mismatch == "library_version":
        libraries = metadata["libraries"]
        if isinstance(libraries, dict):
            metadata["libraries"] = dict.fromkeys(libraries, "0.0.0")

    bundle_dir = models_root / method / version
    bundle_dir.mkdir(parents=True, exist_ok=True)
    extension = _METHOD_EXTENSIONS[method]
    for channel in CHANNEL_ORDER:
        (bundle_dir / f"{channel}.{extension}").write_bytes(channel_artifacts[channel])
    if mismatch == "channel_hash":
        target = bundle_dir / f"G.{extension}"
        target.write_bytes(target.read_bytes() + b"tampered")
    elif mismatch == "missing_channel":
        (bundle_dir / f"R.{extension}").unlink()
    elif mismatch == "extra_channel":
        (bundle_dir / f"X.{extension}").write_bytes(b"extra")

    (bundle_dir / "metadata.json").write_bytes(canonical_json_bytes(metadata))
    return bundle_dir
