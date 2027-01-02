# T-0017 — Training pipeline extension and artifacts for GBDT and masked CNN

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Extend the deterministic training/evaluation pipeline from [T-0014](T-0014-training-evaluation-pipeline.md) to support the GBDT and masked CNN predictor methods: GBDT 32-configuration and CNN 16-configuration grids, deterministic sampling, validation selection, CNN early-stopping hook, refit orchestration, metadata provenance and entrypoint method support. Then run deterministic training and commit the validated GBDT and masked CNN deployment bundles, refreshing the linear bundle if shared pipeline/metadata changes require it. Follow-up tests are written in [T-0017-T](T-0017-T-training-evaluation-pipeline-gbdt-cnn-extension.md).

## Context

[T-0014](T-0014-training-evaluation-pipeline.md) delivers dataset loading, split/sampling, validation metric/selection, metadata provenance, linear pipeline support and the committed linear deployment bundle. [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md) and [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md) define the remaining grids and quantization; GBDT/CNN fit/quantize/artifact helpers come from [T-0015](T-0015-gbdt-predictor.md)/[T-0016](T-0016-masked-cnn-predictor.md) and artifacts via [T-0012](T-0012-model-artifact-bundle-infrastructure.md). This ticket produces the committed GBDT and masked CNN artifacts and keeps the linear artifact consistent; the full 24-image benchmark and results report remain [T-0020](T-0020-train-artifacts-and-full-benchmark.md).

## In scope

- Extend the training-only package under `src/jpg_compress/training/` with GBDT/CNN grid enumeration, sampling orchestration, selection/refit and metadata provenance using existing dataset/split/metric infrastructure from T-0014.
- Extend `python -m jpg_compress.training` entrypoint to support `gbdt`, `masked_cnn` and combined/all-method orchestration while preserving `linear` support.
- After the pipeline is implemented and verified, run deterministic training to produce and commit validated `models/gbdt/v1/` and `models/masked_cnn/v1/` bundles, and deterministically regenerate `models/linear/v1/` if shared metadata or pipeline changes affect the existing linear artifact.
- Never import training code from deployed inference paths.

## Requirements

- Deterministic split and sampling per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) and [T-0014](T-0014-training-evaluation-pipeline.md):
  - Reuse seed `42`, per-image 90/10 split and documented deterministic RNG derivation without changing linear pipelines.
  - GBDT sampling: deterministic uniform-without-replacement 250,000 pixels/channel from training split for tuning and up to 1,000,000 pixels/channel from all pixels for final artifacts, stable isolation per stage/channel/config so results do not depend on grid iteration order.
  - CNN sampling: deterministic 200,000 causal patches/channel/epoch from training split and 20,000 validation patches/channel; spatial/channel constraints use only causal features built with T-0003.
- Validation metric and selection:
  - Reuse the T-0014 conditional residual entropy primary metric, MAE and deterministic tie-breakers for GBDT/CNN; use deployment integer prediction paths from T-0015/T-0016 so selection matches quantization.
  - Exhaustive grids only, no random search: GBDT 32 configurations (T-0015) and CNN 16 configurations (T-0016); select one configuration per method using G/R/B average validation metric.
  - CNN early stopping uses validation metric with patience 10 through the injection hook from T-0016.
- Refit and metadata provenance:
  - After selection, retrain GBDT/CNN G/R/B final deployment artifacts for each method using the selected configuration on all pixels of all 24 images with prescribed sampling amounts/seed, quantize/export via T-0012 layout `models/<method>/<version>/` (default version `v1`, joblib for GBDT, torch for CNN).
  - Metadata records per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) and T-0012: selected configuration, full grid results for all 32/16 configs with validation entropy/MAE, seed 42, split rule, sampling rule, validation metrics, dataset filenames (all 24), library versions, quantization scales/formats, feature/context contract versions, checksums/bundle hash. Metadata is deterministic for identical environment/data/seed.
  - Pipeline writes to the configured models root; committed GBDT and masked CNN artifacts are produced by this ticket, and the existing linear artifact is refreshed here if shared changes require it. Final 24-image benchmark results/report remain T-0020 scope.
- Entrypoint:
  - `uv run python -m jpg_compress.training` supports `--help`, deterministic CPU execution, method/version/models-root/dataset configuration for `linear`, `gbdt`, `masked_cnn` and combined orchestration; prints clear progress/summary; requires `uv sync --group models` for masked CNN and fails with a clear message mentioning it if torch is missing.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md), [docstring standards](../standards/docstrings.md) and [testing standards](../standards/testing.md).

## Out of scope

- Running the full 24-image benchmark, writing final benchmark results/report or verification tests (T-0020/T-0020-T).
- Reimplementing linear pipeline behavior delivered by T-0014 beyond a deterministic refresh required by shared pipeline/metadata changes.
- Codec/container/CLI/benchmark changes.
- Tests; tests belong to [T-0017-T](T-0017-T-training-evaluation-pipeline-gbdt-cnn-extension.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- `uv run python -m jpg_compress.training --help` works without necessarily training; pipeline exposes deterministic GBDT 32/CNN 16 grid enumeration, sampling, selection/refit and metadata writing; CNN path errors clearly if torch is missing.
- `models/gbdt/v1/` and `models/masked_cnn/v1/` contain validated G/R/B deployment artifacts and metadata with complete provenance; `models/linear/v1/` remains validated and consistent with the current shared pipeline.

## Handoff

- Production code and generated deployment artifacts only; do not write or edit tests (tests are written in [T-0017-T](T-0017-T-training-evaluation-pipeline-gbdt-cnn-extension.md)).
- Read all governing ADRs above and [coding standards](../standards/code.md), [docstrings](../standards/docstrings.md), [testing standards](../standards/testing.md).
- Cite governing ADR IDs in module docstrings; training-only package must not be imported by deployed predictor/entropy/codec/format paths; lazy torch import only in CNN training helper.
- Run deterministic GBDT/CNN training with seed 42 and the prescribed grids/sampling into `models/` and commit the resulting validated bundles; refresh `models/linear/v1/` only if shared pipeline/metadata changes affect it. Do not run the final full benchmark or write results/report in this ticket.
- Report changed files, artifact checksums/sizes, and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if RNG derivation, metric aggregation or tie-break order is ambiguous.
