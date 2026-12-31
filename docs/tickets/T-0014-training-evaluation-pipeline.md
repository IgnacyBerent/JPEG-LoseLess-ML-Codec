# T-0014 — Linear training and evaluation pipeline

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Implement the first deterministic training/evaluation pipeline stage: 24 Kodak dataset loading, per-image 90/10 split with seed 42, sampling, validation conditional residual entropy metric with MAE tie-breaker, exhaustive linear 80-configuration grid selection, linear refit, metadata provenance and a training entrypoint supporting `linear`. GBDT/CNN pipeline orchestration is added later by [T-0017](T-0017-training-evaluation-pipeline-gbdt-cnn-extension.md). Follow-up tests are written in [T-0014-T](T-0014-T-training-evaluation-pipeline.md); this ticket changes production code only.

## Context

[C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) fixes the in-sample protocol: all 24 Kodak images only, seed 42, 90/10 per-image pixel split, validation for selection/early stopping, exhaustive grids with no random search, conditional residual entropy primary metric, MAE tie-break, one selected configuration per method via G/R/B average, and refit of final deployment artifacts on all pixels. Linear grids/quantization come from [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md); artifacts/layout/metadata from T-0012. This stage enables the `loco_i` + `linear` × 3-entropy checkpoint (Checkpoint 3) before GBDT/CNN exist.

## In scope

- Training-only package under `src/jpg_compress/training/` (dataset loader, split/sampling, metrics, linear grid enumeration/selection, linear refit orchestration, entrypoint); never imported by deployed inference paths.
- Use fit/quantize/artifact helpers from T-0013 and shared `ContextModel` from T-0005; artifact writing via T-0012.
- `python -m jpg_compress.training` entrypoint (with `--help`) for stage-1 linear training: deterministic seed 42, method/version/models-root/dataset options.
- Extendable pipeline structure so T-0017 can add GBDT/CNN methods without reimplementing dataset/split/metric/metadata logic.

## Requirements

- Dataset loader:
  - Load exactly the 24 provided Kodak PNG images from `dataset/` (`01.png`..`24.png` sorted; reject/clear error if count/names not the 24 dataset files) into canonical G→R→B buffers via lossless conversion (existing PNG conversion tooling or lossless raw RGB extraction; no color transforms/quantization), verifying dimensions/8-bit RGB and losslessness.
  - No unseen images are used for any training, selection or evaluation step.
- Deterministic split and sampling per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md):
  - Seed `42` for all sampling, model initialization, clustering and randomness.
  - Per image, deterministic 90% train / 10% validation pixel split: `n_val = max(1, int(0.10 * height * width))`, `n_train = height * width - n_val`; draw validation indices uniformly without replacement using a documented deterministic RNG (e.g., `numpy.random.default_rng(42)` in sorted image order or stable `SeedSequence([42, image_index])`); every image contributes both splits and all pixels of all 24 images appear in final refit/benchmark.
  - Deterministic uniform-without-replacement sampling of linear training pixels with seed 42 and stable isolation per channel/config so results do not depend on grid iteration order: linear up to 2,000,000 pixels/channel from the training split; sampling must use only causal features built with T-0003. GBDT/CNN sampling rules and orchestration belong to T-0017.
- Validation metric and selection:
  - Primary metric: validation empirical conditional residual entropy in bits per subpixel under the shared `ContextModel` from T-0005 ([E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)): for each channel compute residuals `actual - predicted` on validation pixels, assign context IDs via shared causal context model, compute `H = -sum_{c,r} (count[c,r]/N) * log2(count[c,r]/count[c])` over observed residuals (zero terms ignored), aggregate per channel (total bits / validation subpixels), then average across G/R/B for config selection. Use the deployment integer prediction path from T-0013 so selection matches quantization. No floating inference inside prediction; metric computation may use float/log2 only offline and must be deterministic.
  - Tie-breakers in order per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md): validation mean absolute residual error (MAE), then smaller model artifact size, then faster inference; document deterministic final tie (e.g. lexicographic config).
  - Exhaustive grid only, no random search: linear 80 configurations (T-0013); select one linear configuration using G/R/B average validation metric.
- Refit and metadata provenance:
  - After selection, retrain linear G/R/B final channel artifacts using the selected configuration on all pixels of all 24 images with the prescribed sampling amount/seed, quantize/export via T-0012 layout `models/linear/<version>/` (default version `v1`). The pipeline writes to the configured models root; operationally committed deployment artifacts and final benchmark results belong to T-0020 (the checkpoint may write a temporary linear bundle under a temporary models root for benchmarking).
  - Each `metadata.json` records per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) and T-0012: selected configuration, full linear grid results (all 80 configs with validation entropy/MAE), seed 42, split rule, sampling rule, validation metrics, dataset filenames (all 24), library versions, quantization scales/formats, feature/context contract versions, checksums/bundle hash. Metadata is deterministic for identical environment/data/seed.
- Entrypoint:
  - `uv run python -m jpg_compress.training` supports `--help`, deterministic CPU execution, `--method linear`, version/models-root/dataset configuration, prints clear progress/summary; rejects not-yet-supported methods clearly at this stage. GBDT/CNN method support and `--method` handling are extended by T-0017; torch is not required for linear training.
  - No training code imported by codec/predictor/entropy deployment modules.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md), [docstring standards](../standards/docstrings.md) and [testing standards](../standards/testing.md).

## Out of scope

- GBDT/CNN grid orchestration, sampling and entrypoint extensions (T-0017).
- Actual committed nine-artifact production and full benchmark results/report (T-0020); T-0014 checkpoint runs may write only temporary linear bundles under `/tmp`.
- Codec loop/container/CLI/benchmark matrix (already implemented by earlier tickets).
- Tests; tests belong to [T-0014-T](T-0014-T-training-evaluation-pipeline.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- `uv run python -m jpg_compress.training --help` works without training/torch; linear pipeline exposes deterministic split/sampling, metric/selection, 80-grid enumeration, linear refit and metadata writing; training linear into a temporary models root produces a validated bundle usable by the composition root.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0014-T](T-0014-T-training-evaluation-pipeline.md)).
- Read all governing ADRs above, [coding standards](../standards/code.md), [docstring standards](../standards/docstrings.md) and [testing standards](../standards/testing.md).
- Cite governing ADR IDs in module docstrings; training-only package must not be imported by deployed predictor/entropy/codec/format paths; no torch import required for linear; no committed model artifacts/results in this ticket.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if RNG derivation, metric aggregation or tie-break order is ambiguous.
