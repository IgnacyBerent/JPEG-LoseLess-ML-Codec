# T-0017-T — Tests for GBDT and masked CNN training pipeline extension

- **Type:** tests
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add tests only for the GBDT and masked CNN training/evaluation pipeline extension delivered by [T-0017](T-0017-training-evaluation-pipeline-gbdt-cnn-extension.md): sampling, grid enumeration, selection, CNN early stopping hook, refit orchestration, metadata provenance and entrypoint methods.

## Context

These tests extend the deterministic in-sample protocol tests from T-0014-T without requiring full training or heavy computation in unit tests. The committed GBDT/CNN deployment bundles are produced by T-0017 and verified with the other seven artifacts in T-0020-T; the full 24-image benchmark and report remain T-0020/T-0020-T. Follow [testing standards](../standards/testing.md); use tiny synthetic datasets/mocks and guarded integration smoke.

## In scope

- Unit tests for GBDT/CNN sampling determinism/limits, grid sizes 32/16, selection/tie-break behavior, CNN early stopping patience 10 hook and mocked orchestration.
- Unit tests for metadata provenance writes via T-0012 and entrypoint method support/`--help`/missing-torch error message.
- Static checks for training package isolation/lazy torch/ADR citations.
- Integration tests marked `@pytest.mark.integration` for tiny synthetic pipeline smoke, guarded by available deps.

## Requirements

- **Unit tier (unmarked):**
  - Sampling rules for GBDT (250,000 tuning from train split; up to 1,000,000 final from all pixels) and CNN (200,000 train/epoch; 20,000 validation patches) are deterministic for seed 42, isolated per stage/channel/config and independent of grid iteration order; tuning samples never include validation split.
  - Grid enumeration yields exactly 32 GBDT and 16 CNN configurations matching [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md) and [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), exhaustive with no random search.
  - Conditional residual entropy/MAE/tie-break selection works for GBDT/CNN using deployment integer predictions per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md); CNN early-stopping hook receives validation metric and patience 10.
  - Mocked orchestration selects one config per method using G/R/B average, refits final G/R/B artifacts on all pixels with selected config, and writes metadata containing full grid results/selected config/seed/split rule/validation metrics/dataset files/checksums via T-0012 per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md).
  - `python -m jpg_compress.training --help` returns success without training/torch; linear/gbdt/masked_cnn method selection is accepted; missing torch errors clearly and mentions `uv sync --group models` only when CNN training/load is requested.
- **Static tier (`@pytest.mark.static`):**
  - Training package is not imported by deployed predictor/entropy/codec/format modules; no top-level torch import; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Tiny synthetic dataset/mocked predictor smoke exercises GBDT/CNN extension orchestration and metadata writing without full Kodak/grids; guard optional deps with explicit reasons; never parallelize.

## Out of scope

- Editing production code under `src/`.
- Linear pipeline tests already covered by T-0014-T; running full 24-image training/benchmark or verifying committed artifacts (T-0020/T-0020-T).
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
