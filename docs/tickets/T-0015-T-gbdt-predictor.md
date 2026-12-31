# T-0015-T — Tests for gradient-boosted tree ensemble predictor

- **Type:** tests
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add tests only for the GBDT predictor, training/extraction/quantization helpers and `gbdt` artifacts delivered by [T-0015](T-0015-gbdt-predictor.md).

## Context

These tests pin GBDT configuration coverage, extracted integer tree inference, Q8 leaf accumulation and per-channel joblib bundle. Follow [testing standards](../standards/testing.md) and use tiny synthetic datasets/trees.

## In scope

- Unit tests for grid/config acceptance (32 configs), tree extraction and Q8 quantization/accumulation/rounding/clamp.
- Unit tests for predictor protocol/ID `gbdt`, batch/stream parity, no-future-access and save/load prediction equality.
- Unit tests for threshold routing tie behavior and deterministic integer inference without sklearn predict.
- Static checks for integer-only inference/no sklearn predict/file I/O and package direction/ADR citations.

## Requirements

- **Unit tier (unmarked):**
  - Fixed settings (`max_bins=255`, `early_stopping=False`, `random_state=42`) and all 32 grid combinations (loss/learning rate/max_iter/max_leaf_nodes/min_samples_leaf/L2) are accepted/enumerable by training helper per [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md).
  - Extracted quantized tree representation preserves sklearn tree structure/threshold routing in documented integer/fixed-point form; threshold boundary tie routing is deterministic and tested on hand-built trees.
  - Leaf outputs are signed Q8 int32, baseline included in Q8 integer accumulation (int64), final rounding uses the shared round-half-away-from-zero rule from T-0004, and final predictions clamp to `[0, (1 << bit_depth) - 1]` with MED added per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
  - Predictor ID is `gbdt`; `predict`/`predict_channel` batch and stream outputs are bit-identical on random/tiny/edge images; sentinel current/future/later-channel values never affect features/predictions; save/load via joblib bundle from T-0012 preserves predictions.
  - Per-channel G/R/B artifacts contain channel-specific quantized trees under `gbdt` metadata/checksums per [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md); no channel-identity feature used.
  - Deployed prediction path makes no sklearn `predict`, float matrix/tree calls or file I/O.
- **Static tier (`@pytest.mark.static`):**
  - `predictors/gbdt.py` does not import sklearn/training modules/file I/O; training helper isolated; docstrings cite governing ADR IDs and respect package direction per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):** tiny synthetic fit→extract→save→load→predict smoke with real sklearn/joblib and composition-root resolution/model-bundle validation for `gbdt` plus end-to-end codec roundtrip with a tiny bundle (no Kodak/full grid); guard optional deps with explicit reasons and never parallelize.

## Out of scope

- Editing production code under `src/`.
- Full training/evaluation pipeline, grid selection/refit/dataset handling (T-0014/T-0017).
- Testing other predictors/entropy backends; CLI/benchmark matrix (T-0018/T-0019).
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- `uv run pytest --random -m integration -v` passes or skips optional cases with visible reason.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` for images/features/bundles, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
