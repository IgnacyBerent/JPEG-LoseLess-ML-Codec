# T-0019 — Train nine model artifacts and run full Kodak benchmark

- **Type:** implementation
- **Depends on:** [T-0014](T-0014-training-evaluation-pipeline.md), [T-0018](T-0018-benchmark-matrix.md), [T-0017](T-0017-cli-compress-decompress.md)
- **Governing ADRs:** [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Run the training pipeline to produce the nine deployment model artifacts, run the complete benchmark matrix on all 24 Kodak images, and update `results/README.md` with the full results and explicit in-sample verification status. Follow-up verification tests are written in [T-0019-T](T-0019-T-train-artifacts-and-full-benchmark.md); this ticket produces artifacts/results/report only and does not write tests.

## Context

The assignment requires three ML predictor methods trained on the provided 24 Kodak images, evaluated in-sample, compared against six external baselines and all predictor × entropy combinations per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), with overhead and model artifact size accounted separately ([P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md)). The training entrypoint exists from T-0014 and the benchmark matrix from T-0018; this ticket executes them and records reproducible results.

## In scope

- Run deterministic training for methods `linear`, `gbdt`, `masked_cnn` (version `v1`) on all 24 dataset images with seed 42 and grids (80/32/16) via T-0014 entrypoint (`uv sync --group models` for CNN).
- Generate nine artifacts: `models/linear/v1/{G,R,B}.joblib+metadata.json`, `models/gbdt/v1/{G,R,B}.joblib+metadata.json`, `models/masked_cnn/v1/{G,R,B}.pt+metadata.json` validated via T-0010.
- Run full benchmark on `dataset/` via T-0018 entrypoint producing `results/benchmark_results.csv` with all 24 images × (6 external + 12 custom) rows.
- Create/update `results/README.md` with methodology, full matrix summary tables, selected hyperparameters/validation metrics, artifact sizes, overhead accounting, encode/decode times, in-sample status statement and reproduction commands. Update root `README.md` only if needed to document model/benchmark artifact usage (docs only, no code behavior).
- Record exact commands/environment/library versions in report/metadata.

## Requirements

- Training execution:
  - Use only the 24 provided `dataset/*.png` images; no unseen images; deterministic seed 42, 90/10 per-image split for selection, values from grids in [P-ADR-0002](../adr/predictors/P0002-context-conditioned-linear-regression.md), [P-ADR-0003](../adr/predictors/P0003-gradient-boosted-tree-ensemble.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md); select one configuration per method using G/R/B average validation conditional residual entropy with MAE tie-break; refit final G/R/B artifacts on all pixels of all 24 images ([C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)).
  - Produce exactly 9 physical deployment artifacts (3 methods × 3 channels) plus metadata; artifacts use library-native serializers (`joblib` for linear/GBDT, `torch` `weights_only=True` for masked CNN), quantized integer inference state, valid metadata with full grid results/selected config/seed/split rule/sampling rule/dataset files/library versions/quantization scales/checksums per [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) and T-0010. No raw float checkpoints as deployment artifacts.
  - Validate artifacts through T-0010 loader/validator before benchmarking; broken/mismatched checksums/hashes must fail.
- Benchmark execution:
  - Run full matrix via T-0018 benchmark on all 24 images: 6 external baselines + 12 custom combinations = 18 codec rows/image = 432 data rows in `results/benchmark_results.csv` (unless environment/tool failure makes an external baseline impossible — then stop and report rather than silently dropping; assignment expects all baselines).
  - Custom combinations pair `loco_i`, `linear`, `gbdt`, `masked_cnn` with `rans`, `range`, `golomb_rice` through composition root/codec; verify lossless roundtrip for every custom combination/image; metrics include bits per subpixel, existing bpp convention, ratio, savings, encode/decode times, total compressed size including container/header/coder metadata/tables/payload/CRC, and model artifact bytes separately per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) and [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md).
- Results report (`results/README.md`):
  - Explicitly state results are **in-sample** because custom models are trained/refit on all 24 benchmark images per assignment constraint ([C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)); do not present them as generalization performance.
  - Include summary table(s) per codec/combination with metrics (bits per subpixel/bpp/ratio/savings/times/size/model artifact bytes), selected hyperparameters/validation metrics per predictor, model artifact size breakdown, methodology/split/tuning protocol, predictor and entropy ablation observations, environment/library versions, and reproduction commands; reference ADRs with relative links where documenting decisions.
  - Ensure `results/benchmark_results.csv` matches the report/protocol and all values come from actual runs (no fabricated numbers).
- Operational modifications limited to generated model artifacts under `models/`, benchmark result files under `results/`, and documentation (`results/README.md`, optional root README docs updates). Fix production code only if a real defect blocks training/benchmark (then report; do not change tests/configs/ADRs/standards in this ticket).

## Out of scope

- Writing/editing tests (verification tests belong to [T-0019-T](T-0019-T-train-artifacts-and-full-benchmark.md)).
- Changing ADRs, standards, grids, protocol, seeds or benchmark matrix definitions.
- Deployment/upload/commit of large artifacts beyond repository policy; pushing branches (unless user explicitly requests).
- Tuning beyond the fixed exhaustive grids.

## Acceptance

- `models/` contains the nine validated deployment artifacts under `models/{linear,gbdt,masked_cnn}/v1/` with complete metadata/checksums and selected configs/grid provenance.
- `results/benchmark_results.csv` contains all 24 images × 18 codecs = 432 rows with required metrics and lossless custom verification succeeded.
- `results/README.md` contains complete summary tables, in-sample status statement, protocol/artifacts/environment/reproduction documentation and matches CSV/artifacts.
- `uv run ruff format --check .` and `uv run ruff check .` pass for any touched production/docs-adjacent files (no test edits).

## Handoff

- Implementation/operational ticket: do not add or edit tests (verification tests are written in [T-0019-T](T-0019-T-train-artifacts-and-full-benchmark.md)); do not modify standards, ADRs, grids or protocol definitions.
- Read governing ADRs and [coding standards](../standards/code.md) / [docstring standards](../standards/docstrings.md); ensure any produced metadata/report cites ADR IDs via relative links where prose is authored.
- Run training/benchmark commands with the optional `models` group (`uv sync --group models`) for masked CNN; capture commands, environment/library versions and timing evidence.
- Report changed/generated files, exact commands run, artifact checksums/sizes, row counts, failures/skips with evidence using [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if a tool/model failure prevents completing the full matrix or results differ from protocol.
