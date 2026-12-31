# T-0016-T — Tests for codec loop, composition root and image I/O

- **Type:** tests
- **Depends on:** [T-0016](T-0016-codec-loop-composition-and-image-io.md)
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)

## Goal

Add tests only for the codec loop, composition root, v2 container integration and lossless PPM/PNG image I/O delivered by [T-0016](T-0016-codec-loop-composition-and-image-io.md).

## Context

These tests pin dependency injection at the codec boundary, causal traversal/reconstruction, end-to-end v2 container roundtrip and lossless image I/O. Follow [testing standards](../standards/testing.md); unit tests use stub predictors/entropy, integration tests use real components/tools with guarded skips.

## In scope

- Unit tests for codec loop with injected stub predictor/entropy: traversal order, residual/reconstruction, bounds errors, DI/no construction, no I/O.
- Unit tests for composition root ID/model resolution and error handling; container encode/decode field/model checks.
- Unit tests for PPM P6 parsing/writing and RGB↔G→R→B conversion errors.
- Static checks for composition-root-only construction, package direction, no I/O in codec/predictors/entropy/format, ADR citations.
- Integration tests for lossless PPM/PNG conversion and end-to-end custom compress/decompress roundtrip with real components/tools, guarded by explicit skipif reasons.

## Requirements

- **Unit tier (unmarked):**
  - Injected stub predictor and stub entropy facade record calls; codec traverses channel-major G→R→B then raster row/col, calls prediction before residual coding, updates reconstructed buffer in order, computes `actual = predicted + residual`, and returns pixels identical to input. Injected stubs prove codec constructs no concrete collaborators and performs no file/model I/O.
  - Decoder rejects reconstructed subpixels outside `[0, (1 << bit_depth) - 1]` clearly; unsupported bit depth errors; future/current/later-channel sentinel values never influence stub predictions/entropy contexts per [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md).
  - Composition root resolves IDs `loco_i/linear/gbdt/masked_cnn`, context `shared_causal`, entropy `rans/range/golomb_rice`; rejects unknown IDs before coding; builds correct mapper/backend pairs per [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md) and [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md); composes only through injected components per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md).
  - Model resolution/validation rejects missing/invalid/mismatched bundles and loco_i model misuse clearly; loaded bundle hash/version/method matches container header before decode per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md).
  - Container encode from codec includes exact header component/model fields, coder metadata section, payload length and CRC; deterministic identical bytes; corrupt header/CRC/model mismatch rejected before decode.
  - PPM P6 reader handles comments/whitespace and rejects malformed headers/maxval!=255/truncated/extra bytes; writer produces canonical lossless 8-bit RGB; RGB↔G→R→B conversion preserves exact pixels and rejects wrong shapes/dtypes per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
- **Static tier (`@pytest.mark.static`):**
  - Only composition root constructs concrete predictors/entropy/backends/codec; codec/predictors/entropy/format perform no filesystem/model loading/process I/O; package direction enforced; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Real PPM→PNG→PPM conversion via ffmpeg preserves pixels (guarded `skipif` with explicit ffmpeg reason); real end-to-end file compress/decompress roundtrip for `loco_i` paired with each entropy backend using tiny factory image proves lossless v2 container output and decode; no benchmark/training. Never parallelize.

## Out of scope

- Editing production code under `src/`.
- CLI argument parsing/exit codes (T-0017), benchmark matrix (T-0018), full training/artifacts (T-0019).
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- `uv run pytest --random -m integration -v` passes or skips optional cases with visible reason.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories`, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
