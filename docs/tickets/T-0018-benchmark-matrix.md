# T-0018 — Benchmark matrix and metrics

- **Type:** implementation
- **Depends on:** [T-0016](T-0016-codec-loop-composition-and-image-io.md), [T-0017](T-0017-cli-compress-decompress.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md), [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md)
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)

## Goal

Expand the benchmark harness into the full matrix: 6 external baselines plus 4 predictors × 3 entropy backends = 12 custom combinations, with required metrics including bits per subpixel, existing bpp convention, ratio/savings, encode/decode time, payload size including header/metadata and separate model artifact size. Follow-up tests are written in [T-0018-T](T-0018-T-benchmark-matrix.md); this ticket changes production code only.

## Context

[C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md) requires the full matrix (existing baselines; LOCO-I/MED and each ML predictor combined with every selected entropy coder; predictor and entropy ablations), full overhead accounting and specified metrics. [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md) selects `rans`, `range`, `golomb_rice`; [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md) selects `linear`, `gbdt`, `masked_cnn` plus `loco_i` baseline; [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) keeps model artifact size separate. Existing baseline adapters live in `src/jpg_compress/codecs/` and benchmark orchestration in `src/jpg_compress/cli/benchmark.py`.

## In scope

- Extend `src/jpg_compress/cli/benchmark.py` (or the canonical benchmark layer it delegates to), custom codec adapter in `src/jpg_compress/codecs/own.py` / benchmark adapters, and any lightweight CLI option addition for `--models-root`.
- Keep existing 6 external baseline adapters/CODECS names intact: `Raw (PPM)`, `PNG (orig)`, `PNG (opt)`, `JPG (Q95)`, `LJPEG (p4)`, `JPEG-LS`.
- Compose custom combinations through T-0016 composition root/codec; report complete CSV schema and summary.

## Requirements

- Matrix definition:
  - External baselines: the 6 existing adapters/names exactly as above.
  - Custom combinations: predictors `loco_i`, `linear`, `gbdt`, `masked_cnn` × entropy backends `rans`, `range`, `golomb_rice` = 12 combinations, each with shared `shared_causal` context model and backend-appropriate mapper (`zigzag` for `golomb_rice`; `hybrid_token` for `rans`/`range`), per [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md) and [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md). Use stable custom codec identifiers such as `Own/<predictor>/<entropy>` (document exact format in module docstring).
  - Model artifacts for ML predictors loaded/validated via T-0010/T-0016 from models root (default `models/`; `v1` default); missing/invalid bundles fail clearly naming the method/path rather than silently skipping. `loco_i` uses no model. Entropy backends reuse shared predictor models without retraining ([P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)).
- Metrics and CSV schema (written to `--out`, default `results/benchmark_results.csv`):
  - Required columns: `file,width,height,codec,family,predictor,entropy,size_bytes,size_kb,bits_per_subpixel,bpp,ratio,savings_pct,encode_time_s,decode_time_s,model_artifact_bytes`.
  - `family` is `external` or `custom`; `predictor`/`entropy` identify custom components (empty/blank for external where not applicable).
  - Compressed size accounting per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md): `size_bytes` is total compressed file size including container magic/header/component IDs/model reference/coder metadata/tables/payload length/CRC (never payload-only); `size_kb = size_bytes/1024`; for external baselines use the produced file size.
  - `bits_per_subpixel = size_bytes * 8 / (width * height * 3)` (primary metric); preserve existing bpp convention documented in code/docs: `bpp = size_bytes * 8 / (width * height)` (bits per pixel across RGB); `ratio = (width * height * 3) / size_bytes` vs raw 24-bit RGB; `savings_pct = (1 - size_bytes / (width * height * 3)) * 100`.
  - `encode_time_s` and `decode_time_s` measured deterministically with `time.perf_counter()` around the actual codec operation (document whether file I/O is included; keep same convention across custom combinations). Custom combinations must record both encode and decode times; external baselines record encode time from their adapter and decode time when a lossless/existing decode path is available (document blank/NA if not provided; do not fabricate zero times for actual operations). Zero-time untouched PNG baseline follows existing adapter convention.
  - `model_artifact_bytes`: total bytes of the model bundle used for that row (G/R/B artifacts + metadata.json for ML predictors; 0 for `loco_i` and external baselines), reported separately and never added to `size_bytes`/ratio/savings.
  - Custom encode/decode must be lossless: benchmark decodes each custom `.mjc` and verifies decoded pixels equal the original canonical pixels (fail benchmark run on mismatch); record decode time for that decode.
  - Deterministic row/codec ordering and complete matrix: every image has all 6 external + 12 custom rows (18 rows/image); progress output allowed in benchmark entry module; summary printed with means across images including bits_per_subpixel/bpp/ratio/savings/times/model size, and CSV contains full per-image rows.
- Keep existing CLI `jpg-compress benchmark <folder> --out <csv>` behavior, add `--models-root` if needed (default `Path("models")`); folder images sorted deterministic; missing folder/PNG images error clearly; external tool dependency check unchanged (`ffmpeg`, `optipng`, `cjpeg`).
- Modules cite governing ADR IDs in module docstrings; output size accounting never hides metadata/tables ([C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md)); follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Training artifacts or running the full 24-image benchmark to produce final results/README (T-0019).
- Changing external baseline codecs/tools or predictor/entropy algorithms.
- CLI compress/decompress behavior (T-0017) except benchmark option wiring.
- Tests; tests belong to [T-0018-T](T-0018-T-benchmark-matrix.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Benchmark matrix exposes 6 external + 12 custom combinations, complete CSV schema/metrics, lossless custom decode verification, separate model artifact size and full overhead accounting.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0018-T](T-0018-T-benchmark-matrix.md)).
- Read [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; compose custom combos only through T-0016 composition root; do not run full benchmark/training in this ticket; benchmark entry module remains the allowed print boundary.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if CSV column names/timing convention or custom codec label format need clarification.
