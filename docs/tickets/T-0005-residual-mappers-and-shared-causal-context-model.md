# T-0005 — Residual mappers and shared causal context model

- **Type:** implementation
- **Depends on:** [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md), [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md)
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)

## Goal

Implement deterministic invertible residual mappers (`ZigzagMapper`, `HybridTokenMapper`) and the shared causal `ContextModel` with optional causal bias correction used by every entropy backend. Follow-up tests are written in [T-0005-T](T-0005-T-residual-mappers-and-shared-causal-context-model.md); this ticket changes production code only.

## Context

[E-ADR-0004](../adr/entropy/E0004-entropy-facade.md) separates the entropy facade into residual mapper, shared context model and backend. All selected entropy backends share exact context IDs and optional bias correction for fair comparisons ([E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md)). Context computation must be strictly causal and use the shared causal helper from [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md).

## In scope

- `src/jpg_compress/entropy/mappers.py`: pure `ZigzagMapper` and `HybridTokenMapper`.
- `src/jpg_compress/entropy/context.py`: shared `ContextModel` and optional causal bias correction.
- Pure deterministic integer implementations; no image I/O, codec or predictor dependency.

## Requirements

- `ZigzagMapper`:
  - Deterministic invertible mapping `M(e) = 2e` for `e >= 0`, `M(e) = -2e - 1` for `e < 0`, giving order `0, -1, 1, -2, 2, ...`; inverse recovers signed residual exactly for full supported integer residual range.
  - Reject/validate invalid input types clearly; no statistical state.
- `HybridTokenMapper`:
  - Deterministic invertible mapping per [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md): magnitude token `0` if `r == 0`, else `bit_length(abs(r))`; sign bit only when `r != 0` (`0` positive, `1` negative); `token - 1` mantissa/raw bits equal the low `token - 1` bits of `abs(r)` (highest set bit implicit); inverse restores residual exactly.
  - Expose deterministic token/sign/mantissa encode and token/sign/mantissa decode operations usable by facade/backends, plus maximum-token/alphabet metadata for the 8-bit residual range (`token` in `0..8`, alphabet size 9) and validation for out-of-range inputs.
- Shared `ContextModel`:
  - Stable ID `shared_causal` (wire value) and deterministic mapping from reconstructed canonical image + cursor to an integer context ID in a moderate range (16–32 contexts for rANS table overhead; use 27 contexts in the default model below unless a versioned change is documented).
  - Uses only already reconstructed causal values via the shared neighborhood utility from [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md): left `a`, north `b`, north-west `c`, north-east `d`; never reads current/future pixels, future rows or later channels ([C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md)).
  - Default quantized-gradient context formula: `D1 = d - b`, `D2 = b - c`, `D3 = c - a`; quantize each with dead zone `q(v) = -1 if v < -2 else (1 if v > 2 else 0)`; context id `(q(D1)+1)*9 + (q(D2)+1)*3 + (q(D3)+1)` in `0..26`. Boundary values come from the shared fallback policy.
  - Provide batch channel-plane context computation and streaming context computation at a cursor with exact equality; same immutable logic runs in encoder and decoder for all backends.
- Optional causal bias correction:
  - Shared, reversible, deterministic integer running residual mean estimate per context; default disabled (configurable on facade later), and when enabled encoder and decoder update it identically in processing order.
  - Contract for enabled mode: estimate `b[ctx] = round_div(sum[ctx], count[ctx])` with round-half-away-from-zero (from [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md)); encoder maps `adjusted = raw_residual - b[ctx]`; decoder recovers `raw_residual = decoded_adjusted + b[ctx]`; after each true raw residual update `sum[ctx] += raw_residual`, `count[ctx] += 1`, and rescale deterministically at a documented `N` threshold to bound integers (e.g., halve both while keeping counts ≥ 1). Initial state is `sum=0, count=0` with `b=0`.
  - Bias correction is applied before residual mapping and shared by all backends; no hidden state shared across images.
- All modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Entropy backends, facade/metadata serialization, container and codec loop.
- Predictor features/prediction logic.
- Tests; tests belong to [T-0005-T](T-0005-T-residual-mappers-and-shared-causal-context-model.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Mappers roundtrip signed residuals; context IDs are deterministic, in `0..26`, and batch/stream equal.

## Handoff

- Production code only; do not add or modify tests (tests are written in [T-0005-T](T-0005-T-residual-mappers-and-shared-causal-context-model.md)).
- Read [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; use shared causal helpers from `utils/` and do not import predictors/codecs/CLI/benchmark.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if bias-update details or mapper API are ambiguous.
