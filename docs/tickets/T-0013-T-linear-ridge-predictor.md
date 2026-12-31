# T-0013-T — Tests for context-conditioned linear/ridge predictor

- **Type:** tests
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add tests only for the linear/ridge predictor, training/quantization helpers and `linear` artifacts delivered by [T-0013](T-0013-linear-ridge-predictor.md).

## Context

These tests pin the linear predictor's shared target/features, deterministic Q16.16 integer inference, batch/stream parity and per-channel joblib bundle. Follow [testing standards](../standards/testing.md) and use tiny synthetic samples/factories.

## In scope

- Unit tests for context construction modes/K values, ridge/IRLS-L1 fit behavior, Q16.16 quantization/rounding/clamp and inference.
- Unit tests for predictor protocol/ID `linear`, batch/stream equality, no-future-access and save/load prediction equality.
- Unit tests for grid configuration coverage (80 configurations supported/enumerable with T-0014 orchestration hooks, no full training required).
- Unit tests for composition root resolution of predictor ID `linear` and model bundle loading/validation through T-0012 (explicit path, models root default, missing/invalid/mismatched method/version/hash errors, loaded once).
- Static checks for integer-only inference/no sklearn predict/float, composition-root-only construction, package direction/ADR citations.

## Requirements

- **Unit tier (unmarked):**
  - Feature inputs come from shared causal builder and target is MED residual per [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md); sentinel current/future/later-channel values never affect features/predictions.
  - Quantized-gradient and K-means context constructions produce deterministic context IDs in `0..K-1` for K 4/8/16/32 with seed 42/max_iter 100 settings; persisted context parameters reproduce identical assignments after save/load without float divergence.
  - Ridge L2 and IRLS L1 (10 iterations, epsilon 1e-3) fit helpers produce quantized testable predictions and respect alpha/config parameters; all five alphas and both losses are supported.
  - Weight/bias quantization is signed Q16.16 int32 with documented saturation; int64 dot accumulation and shared round-half-away-from-zero/clamp yield exact predictions on hand-checkable cases and bound outputs to `[0, (1 << bit_depth) - 1]` per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
  - Predictor ID is `linear`; `predict`/`predict_channel` batch and stream outputs are bit-identical on random/tiny/edge images; predictions unchanged after joblib save/load via T-0012 bundle.
  - Per-channel G/R/B artifacts contain separate parameters under method `linear`, metadata/checksums valid per [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md); no channel-identity feature is used.
  - Training helper is deterministic for fixed samples/seed; deployed prediction path has no sklearn/ML-framework predict calls, float matrix ops or I/O.
- **Static tier (`@pytest.mark.static`):**
  - `predictors/linear.py` does not import sklearn/training modules/file I/O; training helpers keep sklearn/joblib out of inference paths; modules cite governing ADR IDs and respect package direction per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):** tiny synthetic fit→save→load→predict smoke with real joblib and composition-root resolution of a temporary `linear` bundle (no Kodak dataset/full grid), plus end-to-end codec roundtrip for `linear` × `golomb_rice` using the tiny bundle; guard optional deps with explicit reasons and never parallelize.

## Out of scope

- Editing production code under `src/`.
- Full training/evaluation pipeline, grid selection/refit, dataset handling (T-0014).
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
