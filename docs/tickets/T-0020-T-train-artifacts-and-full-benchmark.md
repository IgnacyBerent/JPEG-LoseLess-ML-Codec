# T-0020-T — Verification tests for trained artifacts and full benchmark

- **Type:** tests
- **Governing ADRs:** [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add verification tests only for the nine trained artifacts produced by T-0014/T-0017, the full 24-image benchmark results and `results/README.md` in-sample report delivered by [T-0020](T-0020-train-artifacts-and-full-benchmark.md).

## Context

These verification tests confirm the final integration deliverable meets the assignment/ADR protocol without retraining models or running the full benchmark from scratch inside the tests. Deployment artifacts are committed when each method is introduced (T-0014/T-0017); T-0020 verifies or refreshes them transiently if stale and runs the full benchmark/report. Follow [testing standards](../standards/testing.md): tests only, integration tier guarded for required artifacts/dataset/tools with explicit reasons, no production edits.

## In scope

- Integration tests verifying artifact layout/metadata/checksums/selected-but-full-grid provenance for the 9 artifacts via T-0012 validator.
- Integration tests verifying `results/benchmark_results.csv` completeness, schema, metric formulas, matrix coverage, model-artifact accounting and numeric consistency.
- Integration/static-style checks for `results/README.md` in-sample statement, tables/metrics/provenance/reproduction documentation and ADR-relative-link formatting.
- Test-only report if verification reveals missing artifacts/data or protocol violations; no production/artifact mutation.

## Requirements

- **Checkpoint 4 verification:** after T-0020 produces results, verify and analyse the full matrix: 432 rows, all nine artifacts valid/checksummed, all 12 custom combinations lossless on every image, no missing/NaN metric columns, model artifact bytes separated from compressed size, deterministic ordering, and `results/README.md` matching the CSV with explicit in-sample status. Optionally reproduce one image through the CLI/API to confirm determinism; report a compact summary table and any anomalies in the testing handoff.

- **Integration tier (`@pytest.mark.integration`):**
  - Exactly nine physical deployment artifacts exist under `models/{linear,gbdt,masked_cnn}/v1/` (G/R/B each plus metadata.json) from T-0014/T-0017 (or T-0020 refresh); every bundle passes T-0012 validation (schema, method/version, channel hashes, bundle hash, library/version, quantization metadata, checksums) per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) and [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md).
  - Each bundle metadata records seed 42, all 24 dataset filenames, split rule, sampling rule, selected configuration, full exhaustive grid results with 80 linear / 32 GBDT / 16 CNN configurations, validation conditional residual entropy/MAE metrics and quantized deployment formats matching [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md) and [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md); no raw float deployment checkpoints.
  - Artifact loader/save-load sanity on real bundles preserves predictions where cheap/guarded (no full image loop required); torch artifacts load only via `weights_only=True` boundary and tests skip with explicit reason if torch missing.
  - `results/benchmark_results.csv` exists and contains all 24 dataset images × (6 external baselines + 12 custom predictor×entropy combinations) = 432 rows with required columns; external codec names match T-0019; custom combinations cover all 12 with correct predictor/entropy pairing per [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md) and [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md).
  - Metrics recomputed from row values satisfy exact formulas (bits per subpixel, existing bpp convention, ratio, savings_pct, size_kb) per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md); compressed sizes include full container/header/metadata/tables; `model_artifact_bytes` matches bundle directory sizes and is not folded into compressed payload size/ratio/savings; times are present/non-negative for custom rows and documented convention for external rows.
  - `results/README.md` exists and explicitly labels results in-sample due to training/refit on the 24 benchmark images; includes summary results matching CSV/artifacts, selected hyperparameters/validation metrics, model artifact size breakdown, methodology/protocol, environment/library versions and reproduction commands; ADR references use relative Markdown links with ADR IDs as link text per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
  - Optional lossless spot-check: decode at least one custom artifact/image (or small fixture) through T-0009 CLI/codec to confirm end-to-end losslessness if not prohibitively slow; guard missing external tools with explicit reason. Integration tests never parallelize.
- **Unit tier:** no new unit tests required beyond existing tickets; if adding pure CSV/metric-consistency helpers keep unit/unmarked with factories.
- **Static tier (`@pytest.mark.static`):** only if needed to verify README relative links/ADR citation formatting; use existing tier marker/guard rules.

## Out of scope

- Editing production code, model artifacts, benchmark CSV/results/README, tests from earlier tickets' scope, configs or ADRs.
- Retraining or refreshing models or rerunning the full 24-image benchmark matrix inside tests.
- Adding tests for new features not in T-0020.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- `uv run pytest --random -m integration -v` passes (or skips artifact/torch-dependent checks with visible reason if T-0020 outputs are absent in a clean checkout where artifacts are not committed — report clearly).

## Handoff

- Verification tests only; follow [testing standards](../standards/testing.md) and never edit production code, model artifacts, results files, configs or ADRs; never retrain/rerun full benchmark inside tests.
- Run Acceptance commands and report pass/fail with commands/evidence. If verification finds missing artifacts/results, protocol violations or mismatched numbers, leave/isolate the verification test and return a failure report with scenario, command, expected vs actual and relevant ADR link; do not weaken tests, add silent skips or alter generated artifacts.
