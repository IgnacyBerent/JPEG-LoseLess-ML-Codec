# T-0011 — Context-conditioned linear/ridge predictor

- **Type:** implementation
- **Depends on:** [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md), [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md)
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Implement the context-conditioned linear/ridge regression predictor end to end: shared causal features, context construction/quantized artifacts, ridge/IRLS-L1 training, signed Q16.16 int32 inference and per-channel G/R/B joblib artifacts under predictor ID `linear`. Follow-up tests are written in [T-0011-T](T-0011-T-linear-ridge-predictor.md); this ticket changes production code only.

## Context

[P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md) defines the linear/ridge predictor, its grid and quantization; [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md) fixes the shared MED-residual target and causal features; [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) requires per-channel artifacts in one `linear` bundle and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) requires joblib serialization/metadata. Deployed inference must be deterministic integer-only per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).

## In scope

- `src/jpg_compress/predictors/linear.py`: registered `linear` predictor with pure integer inference and batch/stream prediction.
- `src/jpg_compress/training/linear.py`: training/fit/quantize/artifact-build helpers for this method (training-only; never imported by deployed prediction paths).
- `linear` bundle saving/loading through [T-0010](T-0010-model-artifact-bundle-infrastructure.md); `G/R/B` joblib artifacts metadata under method `linear`, version `v1`.

## Requirements

- Model/feature contract:
  - Target is shared MED residual `actual_pixel - MED_prediction`; final prediction is `clamp(round_integer(MED + model_correction), 0, (1 << bit_depth) - 1)` per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md).
  - Inputs come only from the shared causal feature builder from [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md): causal spatial neighbors, gradients/activity/variance, MED value and already-decoded previous channels in G→R→B order (G spatial only, R G+spatial, B G+R+spatial); no current/future pixels or later channels.
  - One conceptual method ID `linear`, with separate per-channel model parameters in the G/R/B bundle; no channel-identity feature in the shared feature vector.
- Context model for this predictor:
  - Support both context constructions from the grid: deterministic quantized gradients and K-means clustering over causal features, with `K in {4, 8, 16, 32}`.
  - K-means uses scikit-learn with `seed = 42`, `max_iter = 100`, deterministic initialization; deployment context assignment must not rely on floating-point distance if it can differ; persist deterministic/quantized context parameters (e.g., fixed-point centers/thresholds) in each channel artifact and use an integer/deterministic assignment path shared by encoder and decoder.
  - Artifact stores all context parameters needed to reproduce context IDs exactly.
- Training:
  - Support exhaustive configurations: context construction `{quantized_gradients, kmeans}`, `K {4,8,16,32}`, ridge `alpha {1e-6, 1e-3, 1e-1, 1, 10}`, loss `{L2 ridge, IRLS L1 with 10 iterations and epsilon 1e-3}` (80 configurations total when enumerated by T-0014); use scikit-learn ridge/closed-form per context for L2 and IRLS weighted ridge for L1.
  - Fit per `(method, channel)` from supplied sampled training pixels (T-0014 handles split/grid orchestration and up to 2,000,000 sampled pixels per channel with seed 42); expose a deterministic fit API accepting samples/features/config and returning deployable quantized channel model + metadata. Training code is not used in deployed inference loops.
  - Quantize weights and bias to signed Q16.16 stored as `int32` with documented saturation/error behavior; accumulate dot products in `int64`; apply shared rounding/clamp from [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md). Document rounding/tie behavior and ensure no sklearn `predict` or float arithmetic in prediction path.
- Inference/predictor contract:
  - Implement the [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md) predictor protocol under stable ID `linear`; `predict` and `predict_channel` batch/stream outputs are bit-identical on the same canonical image including edges/tiny images and do not read current/future/later-channel sentinel values.
  - Loaded bundle is injected; predictor performs no file reads/deserialization/tool calls per pixel.
  - Save/load roundtrip through T-0010 joblib boundary preserves exact integer predictions for all channels.
- Metadata via T-0010 includes selected hyperparameters (when trained), quantization format, per-channel artifact checksums and feature/context contract versions; modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Training/evaluation pipeline orchestration, dataset split/sampling, grid search/selection/refit (T-0014).
- GBDT/CNN predictors, entropy coding, container, codec loop, CLI, benchmark.
- Tests; tests belong to [T-0011-T](T-0011-T-linear-ridge-predictor.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Predictor ID `linear` registered, fits all 80 configurations when invoked, produces Q16.16 int32 per-channel joblib artifacts via T-0010, and inference is deterministic integer-only with batch/stream parity.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0011-T](T-0011-T-linear-ridge-predictor.md)).
- Read [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; keep deployed predictor free of sklearn/float calls and I/O; training helpers must not be imported by inference modules.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if context construction or quantization details are ambiguous.
