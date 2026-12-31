# T-0014-T — Tests for linear training and evaluation pipeline

- **Type:** tests
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add tests only for the linear training/evaluation pipeline delivered by [T-0014](T-0014-training-evaluation-pipeline.md): dataset loader, deterministic split/sampling, validation metric/selection, linear 80-grid enumeration, linear refit orchestration, metadata provenance and entrypoint.

## Context

These tests pin the in-sample deterministic protocol from [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) without requiring full Kodak/grids in unit tests. Follow [testing standards](../standards/testing.md); use tiny synthetic datasets/mocks and guarded integration smoke. Checkpoint 3 uses a temporary linear-trained bundle to benchmark `loco_i` and `linear` × 3 entropies.

## In scope

- Unit tests for dataset loader validation (mock/synthetic images), split fractions/determinism, linear sampling determinism/limits, metric formula, tie-break order and linear grid size/selection.
- Unit tests for forced-bug/mocked orchestration: linear refit on all pixels, G/R/B average selection, metadata provenance writes via T-0012, entrypoint `--help` and rejection of not-yet-supported methods.
- Static checks for training package isolation/ADR citations.
- Integration tests marked `@pytest.mark.integration` for tiny synthetic linear pipeline smoke and Checkpoint 3 benchmark.

## Requirements

- **Unit tier (unmarked):**
  - Dataset loader accepts exactly 24 sorted expected PNG files and converts to canonical G→R→B losslessly; rejects missing/wrong-count/bad-format images clearly; uses no unseen images.
  - Split rule per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) produces `n_val = max(1, int(0.10 * pixels))` validation and remaining train per image, both splits from every image, deterministic for repeated seed 42 runs, different when seed 42 is intentionally altered via factory override; no overlap/omission.
  - Linear uniform sampling limit/seed isolation (up to 2,000,000 pixels/channel) is deterministic and independent of grid iteration order; samples never include validation split for tuning. GBDT/CNN sampling tests belong to T-0017-T.
  - Conditional residual entropy metric computes exact expected bits/subpixel on hand-calculable residual/context examples using shared context IDs, ignores zero-probability terms, aggregates per channel and averages G/R/B; MAE tie-break and subsequent smaller-artifact/faster-inference deterministic final tie work as specified; comparison uses deployment integer predictions per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md).
  - Linear grid enumeration yields exactly 80 configurations matching [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), exhaustive with no random search.
  - Mocked orchestration selects one linear config using G/R/B average, refits final G/R/B artifacts on all pixels with selected config, writes metadata containing full grid results/selected config/seed/split rule/validation metrics/dataset files/checksums via T-0012 per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md).
  - `python -m jpg_compress.training --help` returns success without training/torch; `--method linear` is accepted; not-yet-supported method names are rejected clearly at this stage.
- **Static tier (`@pytest.mark.static`):**
  - Training package is not imported by deployed predictor/entropy/codec/format modules; no top-level torch import; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Tiny synthetic dataset/predictor smoke exercises linear pipeline entrypoint/orchestration and metadata writing without full Kodak/grids; guard optional deps with explicit reasons; never parallelize.
  - **Checkpoint 3 benchmark (`loco_i` and `linear` × 3 entropies):** after tests are green, train a temporary linear bundle using the T-0014 entrypoint with a temporary models root under `/tmp`, then benchmark 1–2 dataset images for `loco_i` and `linear` paired with `golomb_rice`, `range` and `rans`. Measure full `.mjc` size, bits per subpixel, encode/decode time with `time.perf_counter()`, verify lossless roundtrips, and report exact commands/setup/metrics in the testing handoff. Write temporary outputs only under `/tmp`; do not commit models or results.

## Out of scope

- Editing production code under `src/`.
- GBDT/CNN pipeline tests (T-0017-T); running full nine-artifact training/benchmark (T-0020).
- Testing entropy backends/container/codec/CLI/benchmark matrix directly beyond checkpoint integration.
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
- Run the Checkpoint 3 benchmark after tests are green and include its results in the testing handoff; temporary outputs only (`/tmp`). Route benchmark failures through the bug loop to the implementation agent.
