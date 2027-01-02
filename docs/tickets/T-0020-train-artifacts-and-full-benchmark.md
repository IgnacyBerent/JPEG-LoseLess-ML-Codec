# T-0020 — Verify/refresh artifacts and run full Kodak benchmark

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Verify the nine deployment model artifacts produced by T-0014 and T-0017, deterministically refresh any artifact that fails validation or is stale relative to the current pipeline, run the complete benchmark matrix on all 24 Kodak images, and update `results/README.md` with the full results and explicit in-sample verification status. Follow-up verification tests are written in [T-0020-T](T-0020-T-train-artifacts-and-full-benchmark.md); this ticket produces artifact refreshes/results/report only and does not write tests.

## Context

The assignment requires three ML predictor methods trained on the provided 24 Kodak images, evaluated in-sample, compared against six external baselines and all predictor × entropy combinations per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), with overhead and model artifact size accounted separately ([P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md)). Deployment artifacts are produced when each method is introduced: `linear` in T-0014 and `gbdt`/`masked_cnn` in T-0017. T-0017 makes the shared pipeline and metadata final; this ticket verifies or refreshes those artifacts, exercises the benchmark matrix from T-0019 on all 24 images and records reproducible results.

## In scope

- Verify the nine deployment artifacts already produced by T-0014/T-0017: `models/linear/v1/{G,R,B}.joblib+metadata.json`, `models/gbdt/v1/{G,R,B}.joblib+metadata.json`, `models/masked_cnn/v1/{G,R,B}.pt+metadata.json`; deterministically refresh only those that are missing, invalid or stale relative to the current shared pipeline (`uv sync --group models` for CNN).
- Run full benchmark on `dataset/` via T-0019 entrypoint producing `results/benchmark_results.csv` with all 24 images × (6 external + 12 custom) rows.
- Create/update `results/README.md` with methodology, full matrix summary tables, selected hyperparameters/validation metrics, artifact sizes, overhead accounting, encode/decode times, in-sample status statement and reproduction commands. Update root `README.md` only if needed to document model/benchmark artifact usage (docs only, no code behavior).
- Record exact commands/environment/library versions in report/metadata.

## Requirements

- Artifact verification/refresh:
  - Validate all nine existing artifacts through the T-0012 loader/validator (metadata, channel checksums, bundle hashes, library versions, quantization metadata) before benchmarking. Do not retrain when existing artifacts are valid and consistent with the current pipeline.
  - If an artifact must be refreshed, use only the 24 provided `dataset/*.png` images; no unseen images; deterministic seed 42, 90/10 per-image split for selection, values from grids in [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md); select one configuration per method using G/R/B average validation conditional residual entropy with MAE tie-break; refit final G/R/B artifacts on all pixels of all 24 images ([C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)).
  - Ensure exactly 9 physical deployment artifacts (3 methods × 3 channels) plus metadata remain; artifacts use library-native serializers (`joblib` for linear/GBDT, `torch` `weights_only=True` for masked CNN), quantized integer inference state, valid metadata with full grid results/selected config/seed/split rule/sampling rule/dataset files/library versions/quantization scales/checksums per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) and T-0012. No raw float checkpoints as deployment artifacts.
  - Validate artifacts through T-0012 loader/validator after any refresh and before benchmarking; broken/mismatched checksums/hashes must fail.
- Benchmark execution:
  - Run full matrix via T-0019 benchmark on all 24 images: 6 external baselines + 12 custom combinations = 18 codec rows/image = 432 data rows in `results/benchmark_results.csv` (unless environment/tool failure makes an external baseline impossible — then stop and report rather than silently dropping; assignment expects all baselines).
  - Custom combinations pair `loco_i`, `linear`, `gbdt`, `masked_cnn` with `rans`, `range`, `golomb_rice` through composition root/codec; verify lossless roundtrip for every custom combination/image; metrics include bits per subpixel, existing bpp convention, ratio, savings, encode/decode times, total compressed size including container/header/coder metadata/tables/payload/CRC, and model artifact bytes separately per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) and [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md).
- Results report (`results/README.md`):
  - Explicitly state results are **in-sample** because custom models are trained/refit on all 24 benchmark images per assignment constraint ([C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)); do not present them as generalization performance.
  - Include summary table(s) per codec/combination with metrics (bits per subpixel/bpp/ratio/savings/times/size/model artifact bytes), selected hyperparameters/validation metrics per predictor, model artifact size breakdown, methodology/split/tuning protocol, predictor and entropy ablation observations, environment/library versions, and reproduction commands; reference ADRs with relative links where documenting decisions.
  - Ensure `results/benchmark_results.csv` matches the report/protocol and all values come from actual runs (no fabricated numbers).
- Operational modifications limited to refreshed model artifacts under `models/` (only when validation/staleness requires), benchmark result files under `results/`, and documentation (`results/README.md`, optional root README docs updates). Fix production code only if a real defect blocks verification/refresh/benchmark (then report; do not change tests/configs/ADRs/standards in this ticket).

## Out of scope

- Writing/editing tests (verification tests belong to [T-0020-T](T-0020-T-train-artifacts-and-full-benchmark.md)).
- Changing ADRs, standards, grids, protocol, seeds or benchmark matrix definitions.
- Deployment/upload/commit of large artifacts beyond repository policy; pushing branches (unless user explicitly requests).
- Tuning beyond the fixed exhaustive grids.

## Acceptance

- `models/` contains the nine validated deployment artifacts under `models/{linear,gbdt,masked_cnn}/v1/` with complete metadata/checksums and selected configs/grid provenance; any artifact refresh was necessary and deterministic.
- `results/benchmark_results.csv` contains all 24 images × 18 codecs = 432 rows with required metrics and lossless custom verification succeeded.
- `results/README.md` contains complete summary tables, in-sample status statement, protocol/artifacts/environment/reproduction documentation and matches CSV/artifacts.
- `uv run ruff format --check .` and `uv run ruff check .` pass for any touched production/docs-adjacent files (no test edits).

## Handoff

- Implementation/operational ticket: do not add or edit tests (verification tests are written in [T-0020-T](T-0020-T-train-artifacts-and-full-benchmark.md)); do not modify standards, ADRs, grids or protocol definitions.
- Read governing ADRs and [coding standards](../standards/code.md) / [docstring standards](../standards/docstrings.md); ensure any produced metadata/report cites ADR IDs via relative links where prose is authored.
- Verify existing artifacts first; run training refresh only for artifacts that fail validation or are stale relative to the final shared pipeline, and run benchmark commands with the optional `models` group for masked CNN. Capture commands, environment/library versions and timing evidence.
- Report changed/generated files, whether any artifact was refreshed and its checksum/size, exact commands run, row counts, failures/skips with evidence using [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if a tool/model failure prevents completing the full matrix or results differ from protocol.
