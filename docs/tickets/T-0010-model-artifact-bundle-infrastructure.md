# T-0010 — Model artifact bundle infrastructure

- **Type:** implementation
- **Depends on:** [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md)
- **Governing ADRs:** [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)

## Goal

Implement model artifact/bundle infrastructure: per-method/version layouts, metadata schema, checksums, deterministic loading/validation, and joblib/PyTorch serialization boundaries. Follow-up tests are written in [T-0010-T](T-0010-T-model-artifact-bundle-infrastructure.md); this ticket changes production code only.

## Context

All three ML predictor methods are bundles of three per-channel artifacts (9 physical artifacts total) under `models/<method>/<version>/` ([P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)). [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md) requires container headers to reference method/version/content hash and decode to fail clearly without a matching artifact; [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) fixes serializers, metadata contents, validation and library dependency boundaries. Existing `src/jpg_compress/models.py` holds only minimal metadata helpers and must not leave a conflicting second schema.

## In scope

- `src/jpg_compress/format/artifacts.py` (format layer, per [coding standards](../standards/code.md)): bundle layout/path helpers, metadata schema, checksums, serialization helpers, validation and loading.
- Update/consolidate `src/jpg_compress/models.py` so there is one metadata contract (re-export or compatible helpers; no duplicate incompatible schema).
- No predictor/entropy/codec implementation logic; no training, codec loop or CLI wiring.

## Requirements

- Bundle layout: `models/<method>/<version>/` containing `G.<ext>`, `R.<ext>`, `B.<ext>` and `metadata.json`; method IDs exactly `linear`, `gbdt`, `masked_cnn`; default version identifier `"v1"` (non-empty safe path component validated against traversal/separators); extensions are `.joblib` for `linear`/`gbdt` and `.pt` for `masked_cnn`.
- Metadata schema (versioned `schema_version`, deterministic canonical JSON with sorted keys/compact separators):
  - Required fields cover: schema version, predictor method ID, version, channel entries for G/R/B with filename and SHA-256 checksum, deterministic bundle content hash, library/version metadata (required libraries and versions), dataset files list, seed, split/tuning metadata (selected hyperparameters, full grid results, validation metrics/provenance), quantization metadata (quantization formats/scales per channel where applicable), feature-contract version and model architecture/configuration as applicable per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md).
  - Define and document `bundle_hash` as SHA-256 over a canonical deterministic representation of method, version, schema version and all channel file hashes; changing any channel artifact or metadata identity changes the hash. Container model reference (method ID, version, content hash) maps directly to these values.
  - Metadata JSON contains no timestamps or platform-dependent float formatting; channel checksums and bundle hash are recomputed and validated, not trusted blindly.
- Serialization boundaries per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md):
  - Provide helpers to write/read channels with `joblib.dump`/`joblib.load` for scikit-learn-based methods and `torch.save` with `torch.load(..., weights_only=True)` for `masked_cnn`.
  - Quantized deployment state is what gets serialized; raw training checkpoints are not deployment artifacts. Torch must be imported lazily only when loading/saving masked-CNN artifacts; missing torch raises a clear error instructing `uv sync --group models` without breaking default imports.
  - Validate metadata, channel presence, hashes, method/version consistency, schema version and library/version metadata before loading/deserializing artifacts. Reject missing/extraneous channel files, wrong channel set, path traversal, checksum mismatch, bundle-hash mismatch, unsupported schema and library availability/version mismatch with a specific error type carrying the reason. Do not silently fallback/default or swallow exceptions.
  - Expose a loader/validator API used by the composition root/T-0011..T-0013 training artifacts (e.g. validate metadata without deserializing, load validated G/R/B bundle from a models root or explicit bundle directory, resolve referenced hash).
  - No I/O or model loading inside predictor/entropy/codec processing paths; loaded immutable bundle state is injected by the composition/loader boundary ([coding standards](../standards/code.md)).
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Training/fitting/quantization algorithms and predictor inference (T-0011..T-0013, T-0014).
- Container v2 framing changes (T-0015), codec loop/composition root (T-0016), CLI.
- Downloading or vendoring model files.
- Tests; tests belong to [T-0010-T](T-0010-T-model-artifact-bundle-infrastructure.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Bundle metadata/checksum/loader API validates all three channels and library/torch boundaries, with clear errors for missing/corrupt/mismatched bundles.

## Handoff

- Production code only; do not add or modify tests (tests are written in [T-0010-T](T-0010-T-model-artifact-bundle-infrastructure.md)).
- Read [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; keep artifact code in the format layer with no predictor/entropy/codec implementation imports; do not import `torch` at module import time.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if metadata field names or bundle hash definition need clarification.
