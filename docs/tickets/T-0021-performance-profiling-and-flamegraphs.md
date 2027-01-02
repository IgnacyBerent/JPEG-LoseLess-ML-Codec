# T-0021 — Performance profiling, flame graphs and optimization assessment

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)

## Goal

Measure where custom codec time goes during encode and decode on Kodak images, produce per-stage timing breakdowns and flame graphs, and use that evidence to decide whether Cython/native acceleration or pure Python/NumPy optimizations are worthwhile. Follow-up tests are written in [T-0021-T](T-0021-T-performance-profiling-and-flamegraphs.md); this ticket changes production code and generated profiling artifacts only.

## Context

T-0019/T-0022 record aggregate encode/decode times, but not per-stage cost; deployment model artifacts are produced by T-0014/T-0017 and verified by T-0022. Initial inspection of `utils/pixels.py` suggests the vectorized batch path is fast while sequential per-pixel paths may dominate, but this must be confirmed by measurement. This ticket establishes reproducible profiling evidence without changing codec outputs, bitstreams or determinism.

## In scope

- A reproducible profiling entry point/helper (CLI command or benchmark-layer module) that runs selected custom codec combinations on a chosen image.
- Per-stage timing capture for encode and decode separately.
- Flame graph generation (SVG) for representative encode and decode runs.
- A written analysis with optimization recommendations under `results/profiling/`.
- Optional minimal instrumentation seams only if needed; the default production path must remain unchanged in behavior and performance.

## Requirements

- Measure wall-clock time with `time.perf_counter()` for stages, clearly separating:
  - image load and canonical conversion,
  - model artifact loading (reported separately, not mixed into per-image encode/decode),
  - predictor/feature extraction for G/R/B,
  - residual mapping,
  - context model,
  - entropy backend encode/decode,
  - container pack/unpack and validation,
  - decoded pixel verification.
- Profile both paths explicitly: encoder/batch path vs decoder/sequential per-pixel path. State consistently whether file I/O is included or excluded, matching the T-0019 timing convention.
- Cover at least `loco_i` × `{golomb_rice, range, rans}` and representative ML combinations if models and optional torch are available; skip missing combinations with a clear documented reason, never fabricate data.
- Produce flame graphs for encode and decode of the slowest representative configuration using either `py-spy record --format flamegraph` (if available) or `cProfile` plus a flame-graph renderer, recording tool name/version and exact commands. Store artifacts under `results/profiling/` (for example `flamegraph_encode.svg`, `flamegraph_decode.svg`, and raw profile data).
- Write `results/profiling/stage_timings.csv` and `results/profiling/README.md` containing methodology, environment/library versions, reproduction commands, per-stage totals/percentages and observations for both encode and decode.
- Evaluate and rank optimization candidates based on measured hotspots, including:
  - removing per-cursor validation and offset resolution in hot paths,
  - padded arrays, pre-resolved offsets and avoiding tuple/generator overhead,
  - fused NumPy batch kernels versus separate neighborhood extraction,
  - Cython/native extension for the sequential inner loop (neighborhood, prediction, context and entropy) along with build-system, CI, mypy and determinism costs,
  - alternatives such as row/wavefront vectorization where causality is preserved.
- State clearly whether Cython is justified now, which exact function/kernel would be targeted, the expected gain range, and what evidence is missing. Do not implement Cython or change predictor/entropy algorithms in this ticket.
- Generated profiling artifacts are evidence only; do not add test timing thresholds or performance assertions.

## Out of scope

- Implementing Cython/native extensions or production optimizations.
- Changing codec behavior, entropy backends, predictors, ADRs, standards or benchmark metric definitions.
- Running the full benchmark matrix or training pipeline again.
- Tests; tests belong to [T-0021-T](T-0021-T-performance-profiling-and-flamegraphs.md).

## Acceptance

- `results/profiling/README.md`, `results/profiling/stage_timings.csv`, and encode/decode flame graph SVGs exist and come from real runs.
- The report gives a quantitative stage breakdown for both encode and decode, identifies top hotspots, and gives a concrete go/no-go recommendation on Cython and specific lower-cost optimizations.
- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).

## Handoff

- Production profiling code and generated profiling artifacts only; do not edit tests (tests are written in [T-0021-T](T-0021-T-performance-profiling-and-flamegraphs.md)).
- Read [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; do not change codec algorithms, do not add Cython in this ticket, and do not hide failed or skipped profiles.
- Report changed/generated files, exact commands, images/configurations and environment using [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md).
