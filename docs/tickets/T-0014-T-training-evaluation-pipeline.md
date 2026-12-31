# T-0014-T — Tests for training and evaluation pipeline

- **Type:** tests
- **Depends on:** [T-0014](T-0014-training-evaluation-pipeline.md)
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add tests only for the training/evaluation pipeline delivered by [T-0014](T-0014-training-evaluation-pipeline.md): dataset loader, deterministic split/sampling, validation metric/selection, grid enumeration, refit orchestration, metadata provenance and entrypoint.

## Context

These tests pin the in-sample deterministic protocol from [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) without requiring full training or heavy computation in unit tests. Follow [testing standards](../standards/testing.md); use tiny synthetic datasets/mocks and guarded integration smoke.

## In scope

- Unit tests for dataset loader validation (mock/synthetic images), split fractions/determinism, sampling determinism/limits, metric formula, tie-break order, grid sizes and selection.
- Unit tests for forced-bug/mocked orchestration: refit on all pixels, G/R/B average selection, metadata provenance writes via T-0010, entrypoint `--help`.
- Static checks for training package isolation/lazy torch/ADR citations.
- Integration tests marked `@pytest.mark.integration` for tiny synthetic end-to-end pipeline smoke, guarded by available deps; full Kodak training belongs to T-0019 verification.

## Requirements

- **Unit tier (unmarked):**
  - Dataset loader accepts exactly 24 sorted expected PNG files and converts to canonical G→R→B losslessly; rejects missing/wrong-count/bad-format images clearly; uses no unseen images.
  - Split rule per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) produces `n_val = max(1, int(0.10 * pixels))` validation and remaining train per image, both splits from every image, deterministic for repeated seed 42 runs, different when seed 42 is intentionally altered via factory override; no overlap/omission.
  - Uniform sampling limits/seed isolation are deterministic and independent of grid iteration order for linear (2,000,000/channel), GBDT (250,000 tuning; 1,000,000 final) and CNN (200,000/epoch; 20,000 validation) documented derivation; samples never include validation split for tuning.
  - Conditional residual entropy metric computes exact expected bits/subpixel on hand-calculable residual/context examples using shared context IDs, ignores zero-probability terms, aggregates per channel and averages G/R/B; MAE tie-break and subsequent smaller-artifact/faster-inference deterministic final tie work as specified; comparison uses deployment integer predictions per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md).
  - Grid enumeration yields exactly 80 linear, 32 GBDT and 16 CNN configurations matching [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), exhaustive with no random search.
  - Mocked orchestration selects one config per method using G/R/B average, refits final G/R/B artifacts on all pixels with selected config, writes metadata containing full grid results/selected config/seed/split rule/validation metrics/dataset files/checksums via [T-0010](T-0010-model-artifact-bundle-infrastructure.md) per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md); CNN early-stopping hook receives validation metric and patience 10.
  - `python -m jpg_compress.training --help` returns success without training/torch; missing torch only errors clearly when CNN training/load is actually requested.
- **Static tier (`@pytest.mark.static`):**
  - Training package is not imported by deployed predictor/entropy/codec/format modules; no top-level torch import; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Tiny synthetic dataset/predictor smoke exercises pipeline entrypoint/orchestration and metadata writing without full Kodak/grids; guard optional deps with explicit reasons; never parallelize.

## Out of scope

- Editing production code under `src/`.
- Running full nine-artifact training/benchmark (T-0019).
- Testing entropy backends/container/codec/CLI/benchmark matrix directly.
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
