# T-0015 — Gradient-boosted tree ensemble predictor

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Implement the GBDT predictor end to end using scikit-learn `HistGradientBoostingRegressor`, extracting thresholds and quantization-ready tree state for deterministic integer inference, Q8 fixed-point leaf accumulation and per-channel G/R/B joblib artifacts under predictor ID `gbdt`. Follow-up tests are written in [T-0015-T](T-0015-T-gbdt-predictor.md); this ticket changes production code only.

## Context

[P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md) selects `HistGradientBoostingRegressor` with fixed settings, a 32-configuration grid and Q8 leaf output quantization; [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md) fixes target/features; [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) requires deterministic integer inference; [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) requires joblib serialization and metadata. [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) requires one `gbdt` bundle of G/R/B artifacts.

## In scope

- `src/jpg_compress/predictors/gbdt.py`: registered `gbdt` predictor with extracted quantized tree structure and deterministic integer batch/stream inference.
- `src/jpg_compress/training/gbdt.py`: HistGradientBoosting training, tree extraction/quantization and artifact-build helpers (training-only; never imported by deployed inference paths).
- `gbdt` bundle saving/loading through T-0012; `G/R/B` joblib artifacts metadata under method `gbdt`, version `v1`.
- Composition root wiring in `cli/composition.py`: resolve predictor ID `gbdt`, resolve/validate the matching per-channel G/R/B model bundle through T-0012 (explicit bundle path or `models/gbdt/v1/` under the provided models root, method/version/hash validation, loaded once and injected), update container model reference fields, and keep all concrete construction in the composition root.

## Requirements

- Model/feature contract:
  - Shared MED-residual target `actual_pixel - MED_prediction` and shared causal feature builder from T-0003 / [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md): causal spatial neighbors, gradients/activity/variance, MED value and previous-channel values in G→R→B order. No current/future pixels/rows/later channels; no channel-identity feature.
  - One conceptual predictor ID `gbdt` with separate per-channel models bundled as G/R/B; G spatial-only, R G+spatial, B G+R+spatial.
- Training:
  - Estimator: scikit-learn `HistGradientBoostingRegressor` with fixed settings `max_bins = 255`, `early_stopping = False`, `random_state = 42`; tune loss `squared_error`/`absolute_error`.
  - Tuned grid (32 configurations, enumerated by T-0017): loss `{squared_error, absolute_error}`, learning rate `{0.05, 0.1}`, max iterations `{150, 300}`, max leaf nodes `{31, 63}`, min samples per leaf `50`, L2 regularization `{0.0, 0.1}`.
  - Sampling sizes are owned by T-0017: 250,000 pixels/channel uniformly from training split for tuning; up to 1,000,000 pixels/channel uniformly from all pixels with seed 42 for final artifacts. T-0015 exposes deterministic fit/extraction API accepting sampled features/targets/config.
  - Trees remain shallow per configured limits; training code not imported by deployed inference paths.
- Extracted deterministic integer inference:
  - Extract each trained tree's node structure/thresholds and leaf values from the serialized sklearn model into a deployable integer structure; persist that quantized structure via joblib per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) (raw training estimator/checkpoints are not the deployment contract).
  - Represent tree thresholds as extracted deterministic integers/fixed-point (document the exact scale/rounding, e.g. signed fixed-point threshold comparison) and do integer feature comparison during traversal; document tie behavior so left/right routing is deterministic across platforms.
  - Quantize leaf outputs to signed Q8 fixed-point stored as `int32`; include baseline/initial prediction in the same Q8 integer form; accumulate tree outputs in `int64`. Final correction is rounded from Q8 to integer pixel units using the shared rounding rule from T-0004, then `predicted = clamp(MED + correction, 0, (1 << bit_depth) - 1)` per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md). Handle saturation explicitly.
  - No sklearn `predict`, floating-point tree traversal or framework calls in deployed inference loops; prediction is deterministic integer/NumPy integer operations.
- Inference/predictor contract:
  - Implement T-0004 predictor protocol under ID `gbdt`; `predict` and `predict_channel` batch/stream outputs are bit-identical including tiny/edge images and never read sentinel current/future/later-channel values.
  - Loaded bundle is injected once; no file I/O/model loading per pixel. Save/load via T-0012 joblib boundary preserves exact predictions.
- Metadata via T-0012 includes fixed settings/hyperparameters, Q8 quantization details, thresholds/leaf structure version, per-channel checksums and feature contract version; modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Composition/model-loading contract: explicit model path must be a valid bundle directory; otherwise resolve `models/gbdt/v1/` under the provided models root. Validate method/version/hash and inject the loaded bundle once; missing/invalid/mismatch fails clearly before encoding/decoding per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) and [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md). Do not construct concrete components outside the composition root.

## Out of scope

- Training/evaluation orchestration, split/sampling, grid search/selection/refit and committed deployment artifacts (T-0014/T-0017).
- Linear/CNN predictors, other entropy coding, CLI, benchmark.
- Tests; tests belong to [T-0015-T](T-0015-T-gbdt-predictor.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Predictor ID `gbdt` registered and wired through the composition root with validated model bundle loading, supports all 32 grid configurations via training helper, builds Q8-int32 per-channel joblib artifacts via T-0012, and inference is deterministic integer-only with batch/stream parity.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0015-T](T-0015-T-gbdt-predictor.md)).
- Read [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; keep deployed `predictors/gbdt.py` free of sklearn/float/I/O; training helpers deterministic and isolated.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if threshold quantization/tie rules are ambiguous.
