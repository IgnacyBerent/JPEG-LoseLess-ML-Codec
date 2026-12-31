# T-0021-T — Tests for profiling outputs and reporting helpers

- **Type:** tests
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)

## Goal

Add verification tests only for the profiling entry point, profiling artifacts and analysis report delivered by [T-0021](T-0021-performance-profiling-and-flamegraphs.md).

## Context

T-0021 adds profiling helpers and generates per-stage timing, flame graph and analysis artifacts under `results/profiling/`. These tests verify the helpers and artifacts are well-formed and reproducible without making wall-clock timing assertions. Follow [testing standards](../standards/testing.md): tests only, integration tier guarded for required artifacts/dataset/tools with explicit reasons, no production edits.

## In scope

- Unit tests for new stage-timing aggregation/formatting helpers using factories.
- Integration tests verifying `results/profiling/` artifacts and report contents.
- Test-only report if verification reveals missing artifacts or schema violations; no production or artifact mutation.

## Requirements

- **Unit tier:**
  - Test any new pure helpers that aggregate, format or validate stage timings and write CSV/JSON output, using small fixture inputs; assert schema, ordering and numeric preservation without wall-clock thresholds.
  - Keep profiling/helper failures explicit rather than silently skipped.
- **Integration tier (`@pytest.mark.integration`):**
  - Guard on required profiling artifacts under `results/profiling/` and dataset images with explicit skip reasons when absent.
  - Verify `results/profiling/stage_timings.csv` exists with documented columns, required stage names, non-negative finite durations and consistent encode/decode separation.
  - Verify `results/profiling/README.md` exists and includes methodology, environment/library versions, reproduction commands, per-stage breakdown/percentage observations for encode and decode, hotspot identification and a concrete Cython/optimization recommendation.
  - Verify encode and decode flame graph SVG files exist, are well-formed XML/SVG and are non-empty.
  - Verify documented skipped combinations include reasons rather than fabricated timings if any were skipped.
- **Static tier (`@pytest.mark.static`):** only if needed to verify ADR relative-link/citation formatting in the profiling report; use existing tier marker/guard rules.
- Do not assert on wall-clock performance thresholds or absolute runtime values in tests.

## Out of scope

- Editing production code, profiling artifacts, results files, tests from earlier tickets' scope, configs or ADRs.
- Rerunning profiling, training or the full benchmark inside tests.
- Testing Cython or optimizations not implemented in T-0021.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- `uv run pytest --random -m integration -v` passes (or skips artifact-dependent checks with visible reasons if T-0021 outputs are absent in a clean checkout).

## Handoff

- Verification tests only; follow [testing standards](../standards/testing.md) and never edit production code, profiling artifacts, results files, configs or ADRs; never rerun profiling/training/full benchmark inside tests.
- Run acceptance commands and report pass/fail with commands/evidence. If verification finds missing artifacts, schema violations or mismatched claims, leave/isolate the verification test and return a failure report with scenario, command, expected vs actual and relevant ADR link; do not weaken tests, add silent skips or alter generated artifacts.
