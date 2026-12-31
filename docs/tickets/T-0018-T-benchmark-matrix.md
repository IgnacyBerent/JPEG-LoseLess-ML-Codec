# T-0018-T — Tests for benchmark matrix and metrics

- **Type:** tests
- **Depends on:** [T-0018](T-0018-benchmark-matrix.md)
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)

## Goal

Add tests only for the benchmark matrix, metric calculations, CSV schema, model-artifact accounting and custom decode verification delivered by [T-0018](T-0018-benchmark-matrix.md).

## Context

These tests pin the full benchmark protocol and overhead accounting without running the full 24-image/full-tool benchmark in unit tests. Follow [testing standards](../standards/testing.md): unit tests with mocked adapters/codec/IO; small integration benchmark cases with factory images/tiny bundles/tools guarded by explicit skips.

## In scope

- Unit tests for matrix enumeration (6 external + 12 custom), metric formulas, overhead accounting, model artifact size separation, CSV schema/ordering and failure handling.
- Unit tests for custom decode losslessness check and timing call boundaries.
- Static checks for benchmark print boundary/composition usage/ADR citations and absence of payload-only size accounting.
- Integration tests with tiny synthetic images/bundles/adapters or real tools where available, guarded and never parallelized.

## Requirements

- **Unit tier (unmarked):**
  - Matrix enumeration yields exactly the 6 existing external baseline names and 12 custom combinations (4 predictors × 3 entropy) with correct mapper pairing and stable codec identifiers per [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md) and [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md).
  - Metric calculations match exact formulas with mocked sizes/dimensions: `bits_per_subpixel`, existing `bpp` convention, `ratio`, `savings_pct`, size_kb; payload size uses full container/header/metadata bytes, never payload-only per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md).
  - `model_artifact_bytes` sums only bundle files (G/R/B/metadata) for ML rows, is 0 for `loco_i`/external, and is not included in `size_bytes`, `ratio` or `savings_pct` per [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md).
  - CSV written by mocked benchmark has required columns and full per-image rows (18 rows/image for mock images) in deterministic order; summary aggregates means; timing fields populated for actual operations and custom rows have both encode/decode times.
  - Custom decode verification compares reconstructed canonical pixels to original and fails the benchmark on mismatch; missing/invalid model bundle fails clearly naming path/method; missing/empty folder errors clearly; external decode-unavailable convention is documented and tested if applicable.
  - Custom combinations flow through T-0016 composition root with injected components (no direct concrete construction in benchmark loop); mocked adapters/codec assert option flow (`models_root`, predictor/entropy IDs).
- **Static tier (`@pytest.mark.static`):**
  - Benchmark module is an allowed print/entry boundary; no payload-only size accounting or bypass of composition root; module docstrings cite governing ADR IDs and respect package direction per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Tiny factory PPM/PNG benchmark run with substituted/mocked external adapters or real tools (guarded by per-tool `skipif` reasons) and tiny/fake bundles proves CSV/row schema and custom lossless roundtrip without full Kodak/training; never parallelize.

## Out of scope

- Editing production code under `src/`.
- Running full 24-image trained-model benchmark and updating results/README (T-0019/T-0019-T).
- Testing predictor/entropy internals; adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- `uv run pytest --random -m integration -v` passes or skips optional cases with visible reason.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` for images/bundles, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
