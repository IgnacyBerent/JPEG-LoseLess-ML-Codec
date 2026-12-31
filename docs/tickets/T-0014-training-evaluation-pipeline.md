# T-0014 — Training and evaluation pipeline

- **Type:** implementation
- **Depends on:** [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md), [T-0011](T-0011-linear-ridge-predictor.md), [T-0012](T-0012-gbdt-predictor.md), [T-0013](T-0013-masked-cnn-predictor.md)
- **Governing ADRs:** [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Implement the complete deterministic training/evaluation pipeline: 24 Kodak dataset loading, per-image 90/10 split with seed 42, sampling, validation conditional residual entropy metric with MAE tie-breaker, exhaustive grids (linear 80, GBDT 32, CNN 16), configuration selection, refit on all pixels, metadata provenance and a training entrypoint. Follow-up tests are written in [T-0014-T](T-0014-T-training-evaluation-pipeline.md); this ticket changes production code only.

## Context

[C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) fixes the in-sample protocol: all 24 Kodak images only, seed 42, 90/10 per-image pixel split, validation for selection/early stopping, exhaustive grids with no random search, conditional residual entropy primary metric, MAE tie-break, one selected configuration per method via G/R/B average, and refit of final deployment artifacts on all pixels. Model-specific grids/quantization come from [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md); artifacts/layout/metadata from [T-0010](T-0010-model-artifact-bundle-infrastructure.md).

## In scope

- Training-only package under `src/jpg_compress/training/` (dataset loader, split/sampling, metrics, grid enumeration/selection, orchestration, entrypoint); never imported by deployed inference paths.
- Use fit/quantize/artifact helpers from T-0011/T-0012/T-0013 and shared `ContextModel` from T-0005; artifact writing via T-0010.
- `python -m jpg_compress.training` entrypoint (with `--help`), deterministic seed 42, method selection, models root/version options.

## Requirements

- Dataset loader:
  - Load exactly the 24 provided Kodak PNG images from `dataset/` (`01.png`..`24.png` sorted; reject/clear error if count/names not the 24 dataset files) into canonical G→R→B buffers via lossless conversion (existing PNG conversion tooling or lossless raw RGB extraction; no color transforms/quantization), verifying dimensions/8-bit RGB and losslessness.
  - No unseen images are used for any training, selection or evaluation step.
- Deterministic split and sampling per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md):
  - Seed `42` for all sampling, model initialization, clustering and PyTorch/sklearn randomness.
  - Per image, deterministic 90% train / 10% validation pixel split: `n_val = max(1, int(0.10 * height * width))`, `n_train = height * width - n_val`; draw validation indices uniformly without replacement using a documented deterministic RNG (e.g., `numpy.random.default_rng(42)` in sorted image order or stable `SeedSequence([42, image_index])`); every image contributes both splits and all pixels of all 24 images appear in final refit/benchmark.
  - Deterministic uniform-without-replacement sampling of training pixels with seed 42 and stable isolation per stage/channel/config so results do not depend on grid iteration order: linear up to 2,000,000 pixels/channel from training split; GBDT 250,000/channel for tuning and up to 1,000,000/channel from all pixels for final artifacts; CNN 200,000 causal patches/channel/epoch from training split and 20,000 validation patches/channel. Document exact RNG derivation and spatial/channel constraints (sampling must use only causal features built with T-0003).
- Validation metric and selection:
  - Primary metric: validation empirical conditional residual entropy in bits per subpixel under the shared `ContextModel` from T-0005 ([E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)): for each channel compute residuals `actual - predicted` on validation pixels, assign context IDs via shared causal context model, compute `H = -sum_{c,r} (count[c,r]/N) * log2(count[c,r]/count[c])` over observed residuals (zero terms ignored), aggregate per channel (total bits / validation subpixels), then average across G/R/B for config selection. Use the deployment integer prediction path from the predictor so selection matches quantization. No floating inference inside prediction; metric computation may use float/log2 only offline and must be deterministic.
  - Tie-breakers in order per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md): validation mean absolute residual error (MAE), then smaller model artifact size, then faster inference; document deterministic final tie (e.g. lexicographic config).
  - Exhaustive grids only, no random search: linear 80 configurations (T-0011), GBDT 32 (T-0012), CNN 16 (T-0013). One configuration selected per predictor method using G/R/B average validation metric; CNN early stopping uses validation metric with patience 10 (hook from T-0013).
- Refit and metadata provenance:
  - After selection, retrain G/R/B final deployment artifacts for each method using selected configuration on all pixels of all 24 images with the prescribed sampling amounts/seed, quantize/export via T-0010 layout `models/<method>/<version>/` (default version `v1`) and joblib/torch serializers per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md).
  - Each `metadata.json` records per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) and T-0010: selected configuration, full grid results (all configs with validation entropy/MAE), seed 42, split rule, sampling rule, validation metrics, dataset filenames (all 24), library versions, quantization scales/formats, feature/context contract versions, checksums/bundle hash. Metadata is deterministic for identical environment/data/seed.
- Entrypoint: `uv run python -m jpg_compress.training` supports `--help`, deterministic CPU execution, method/version/models-root/dataset configuration, prints clear progress/summary; requires `uv sync --group models` for masked CNN and fails with clear message if torch missing. No training code imported by codec/predictor/entropy deployment modules.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md), [docstring standards](../standards/docstrings.md) and [testing standards](../standards/testing.md).

## Out of scope

- Actually running full training to produce the nine artifacts or benchmark results (T-0019).
- Codec loop/container/CLI compress/decompress/benchmark matrix (T-0015..T-0018).
- Tests; tests belong to [T-0014-T](T-0014-T-training-evaluation-pipeline.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- `uv run python -m jpg_compress.training --help` works without necessarily training; pipeline logic exposes deterministic split/sampling, metric/selection/grid enumeration (80/32/16), refit and metadata writing.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0014-T](T-0014-T-training-evaluation-pipeline.md)).
- Read all governing ADRs above, [coding standards](../standards/code.md), [docstring standards](../standards/docstrings.md) and [testing standards](../standards/testing.md).
- Cite governing ADR IDs in module docstrings; training-only package must not be imported by deployed predictor/entropy/codec/format paths; lazy torch import only in CNN training helper; no full training run in this ticket.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if RNG derivation, metric aggregation or tie-break order is ambiguous.
