# T-0010-T — Tests for model artifact bundle infrastructure

- **Type:** tests
- **Depends on:** [T-0010](T-0010-model-artifact-bundle-infrastructure.md)
- **Governing ADRs:** [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)

## Goal

Add tests only for model artifact/bundle layout, metadata, checksums, loading/validation and serialization boundaries delivered by [T-0010](T-0010-model-artifact-bundle-infrastructure.md).

## Context

These tests pin the per-channel bundle format and trust boundary that every ML predictor and the container rely on. Follow [testing standards](../standards/testing.md); use the model-bundle factories.

## In scope

- Unit tests for paths/layout, metadata schema/determinism, checksums/bundle hash, validation failures and serialization roundtrips.
- Static checks for torch lazy-import boundary, format-layer isolation, ADR citations and duplicate metadata schema absence.
- Integration tests only for real library roundtrip where factory jobs/tiny artifacts suffice (no training).

## Requirements

- **Unit tier (unmarked):**
  - Layout resolves `models/<method>/<version>/{G,R,B}.{joblib|pt}+metadata.json` for all three methods; rejects unsafe/traversal method/version values.
  - Metadata schema includes required provenance fields (method, version, channel filenames/SHA-256, bundle hash, library versions, dataset files, seed, split/tuning metadata, validation metrics, quantization metadata/architecture) per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) and [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md); canonical serialization is deterministic byte-for-byte.
  - Checksum validation detects modified/missing/extra channel artifacts, wrong channel names/sets and tampered bundle hash; bundle hash changes when artifacts or identity change and matches recomputation.
  - Validation rejects unsupported schema version, method/version mismatch, malformed JSON, unsafe paths and absent/incompatible required library metadata with specific errors; failed validation prevents deserialization/loading.
  - Save/load roundtrip via joblib preserves object equality and via torch uses `weights_only=True` semantics for tiny state (guarded `skipif` with explicit reason when torch/models group absent; no unguarded torch import at module import time).
  - Missing torch produces clear error mentioning `uv sync --group models`; default package import does not require torch.
  - Loader/validator resolves container model reference (method, version, hash) and rejects mismatches per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md); loaded bundle state is immutable/injected, no file reads in predictor paths.
- **Static tier (`@pytest.mark.static`):**
  - Format artifact modules do not import predictors/entropy/codecs/CLI/benchmark implementations; `torch` is not imported at module top-level; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md); only one metadata schema exists.
- **Integration tier (`@pytest.mark.integration`):**
  - Optional real joblib/torch tiny bundle save→validate→load→use roundtrip when `torch` is available via guarded skip reason; no training or dataset needed. Never parallelize integration runs.

## Out of scope

- Editing production code under `src/`.
- Training predictors, container codec loop or CLI.
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- `uv run pytest --random -m integration -v` passes or skips torch cases with visible reason.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` bundle/header builders, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
