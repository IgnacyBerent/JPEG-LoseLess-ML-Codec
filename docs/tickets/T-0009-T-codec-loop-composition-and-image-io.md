# T-0009-T — Tests for codec loop, composition root and image I/O

- **Type:** tests
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)

## Goal

Add tests only for the codec loop, composition root, v2 container integration and lossless PPM/PNG image I/O delivered by [T-0009](T-0009-codec-loop-composition-and-image-io.md).

## Context

These tests pin dependency injection at the codec boundary, causal traversal/reconstruction, end-to-end v2 container roundtrip and lossless image I/O. Follow [testing standards](../standards/testing.md); unit tests use stub predictors/entropy, integration tests use real components/tools with guarded skips.

## In scope

- Unit tests for codec loop with injected stub predictor/entropy: traversal order, residual/reconstruction, bounds errors, DI/no construction, no I/O.
- Unit tests for stage-1 composition root ID resolution (`loco_i`, `shared_causal`, `golomb_rice`) and error handling; container encode/decode field checks for the stage-1 components.
- Unit tests for PPM P6 parsing/writing and RGB↔G→R→B conversion errors.
- Static checks for composition-root-only construction, package direction, no I/O in codec/predictors/entropy/format, ADR citations.
- Integration tests for lossless PPM/PNG conversion, end-to-end `loco_i` × `golomb_rice` compress/decompress roundtrip, and the Checkpoint 1 benchmark, guarded by explicit skipif reasons.

## Requirements

- **Unit tier (unmarked):**
  - Injected stub predictor and stub entropy facade record calls; codec traverses channel-major G→R→B then raster row/col, calls prediction before residual coding, updates reconstructed buffer in order, computes `actual = predicted + residual`, and returns pixels identical to input. Injected stubs prove codec constructs no concrete collaborators and performs no file/model I/O.
  - Decoder rejects reconstructed subpixels outside `[0, (1 << bit_depth) - 1]` clearly; unsupported bit depth errors; future/current/later-channel sentinel values never influence stub predictions/entropy contexts per [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md).
  - Stage-1 composition root resolves predictor ID `loco_i`, context `shared_causal`, entropy ID `golomb_rice`; rejects unknown or not-yet-wired IDs before coding; builds the `zigzag` mapper + Golomb-Rice backend pair per [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md) and [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md); composes only through injected components per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md). Wiring/tests for `range`, `rans` and ML predictors/model bundles belong to their later tickets.
  - `loco_i` model misuse (providing a model path/reference) is rejected clearly; ML model resolution/validation tests belong to T-0013-T/T-0015-T/T-0016-T.
  - Container encode from codec includes exact header component fields (null model reference for `loco_i`), coder metadata section, payload length and CRC; deterministic identical bytes; corrupt header/CRC/model mismatch rejected before decode.
  - PPM P6 reader handles comments/whitespace and rejects malformed headers/maxval!=255/truncated/extra bytes; writer produces canonical lossless 8-bit RGB; RGB↔G→R→B conversion preserves exact pixels and rejects wrong shapes/dtypes per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
- **Static tier (`@pytest.mark.static`):**
  - Only composition root constructs concrete predictors/entropy/backends/codec; codec/predictors/entropy/format perform no filesystem/model loading/process I/O; package direction enforced; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Real PPM→PNG→PPM conversion via ffmpeg preserves pixels (guarded `skipif` with explicit ffmpeg reason); real end-to-end file compress/decompress roundtrip for `loco_i` × `golomb_rice` using a tiny factory image proves lossless v2 container output and decode. Never parallelize.
  - **Checkpoint 1 benchmark (`loco_i` × `golomb_rice`):** after the suite is green, run a temporary benchmark on 1–2 dataset images (or a deterministic temporary image if the dataset is unavailable, with explicit reason) using the composition root / `codecs.own` API. Measure full `.mjc` size, bits per subpixel, encode/decode time with `time.perf_counter()`, verify lossless roundtrip, and report exact commands/setup/metrics in the testing handoff. Write temporary outputs only under `/tmp`; do not commit results or models.

## Out of scope

- Editing production code under `src/`.
- Wiring/tests for `range`/`rans` (T-0010/T-0011), ML predictors/model bundles (T-0013/T-0015/T-0016), CLI argument parsing/exit codes (T-0018), benchmark matrix (T-0019), full training/artifacts (T-0014/T-0017/T-0020).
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
- Run the Checkpoint 1 benchmark after tests are green and include its results in the testing handoff. Route any benchmark failure through the bug loop to the implementation agent; do not fix production code here.
