# T-0017 — Training and evaluation pipeline extension for GBDT and masked CNN

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Extend the deterministic training/evaluation pipeline from [T-0014](T-0014-training-evaluation-pipeline.md) to support the GBDT and masked CNN predictor methods: GBDT 32-configuration and CNN 16-configuration grids, deterministic sampling, validation selection, CNN early-stopping hook, refit orchestration, metadata provenance and entrypoint method support. Follow-up tests are written in [T-0017-T](T-0017-T-training-evaluation-pipeline-gbdt-cnn-extension.md); this ticket changes production code only.

## Context

[T-0014](T-0014-training-evaluation-pipeline.md) delivers dataset loading, split/sampling, validation metric/selection, metadata provenance and linear pipeline support. [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md) and [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md) define the remaining grids and quantization; GBDT/CNN fit/quantize/artifact helpers come from [T-0015](T-0015-gbdt-predictor.md)/[T-0016](T-0016-masked-cnn-predictor.md) and artifacts via [T-0012](T-0012-model-artifact-bundle-infrastructure.md). The full nine-artifact production run and results report remain [T-0020](T-0020-train-artifacts-and-full-benchmark.md).

## In scope

- Extend the training-only package under `src/jpg_compress/training/` with GBDT/CNN grid enumeration, sampling orchestration, selection/refit and metadata provenance using existing dataset/split/metric infrastructure from T-0014.
- Extend `python -m jpg_compress.training` entrypoint to support `gbdt`, `masked_cnn` and combined/all-method orchestration while preserving `linear` support.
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
  - Pipeline writes to the configured models root; committed nine-artifact production and final benchmark results/report belong to T-0020.
- Entrypoint:
  - `uv run python -m jpg_compress.training` supports `--help`, deterministic CPU execution, method/version/models-root/dataset configuration for `linear`, `gbdt`, `masked_cnn` and combined orchestration; prints clear progress/summary; requires `uv sync --group models` for masked CNN and fails with a clear message mentioning it if torch is missing.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md), [docstring standards](../standards/docstrings.md) and [testing standards](../standards/testing.md).

## Out of scope

- Actually running full training to produce the nine committed artifacts or benchmark results/report (T-0020).
- Reimplementing linear pipeline behavior delivered by T-0014; codec/container/CLI/benchmark changes.
- Tests; tests belong to [T-0017-T](T-0017-T-training-evaluation-pipeline-gbdt-cnn-extension.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- `uv run python -m jpg_compress.training --help` works without necessarily training; pipeline exposes deterministic GBDT 32/CNN 16 grid enumeration, sampling, selection/refit and metadata writing; CNN path errors clearly if torch is missing.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0017-T](T-0017-T-training-evaluation-pipeline-gbdt-cnn-extension.md)).
- Read all governing ADRs above and [coding standards](../standards/code.md), [docstring standards](../standards/docstrings.md), [testing standards](../standards/testing.md).
- Cite governing ADR IDs in module docstrings; training-only package must not be imported by deployed predictor/entropy/codec/format paths; lazy torch import only in CNN training helper; do not run full training or write committed artifacts/results in this ticket.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if RNG derivation, metric aggregation or tie-break order is ambiguous.
