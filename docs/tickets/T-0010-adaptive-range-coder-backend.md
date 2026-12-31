# T-0010 — Adaptive context-conditioned range-coder backend

- **Type:** implementation
- **Governing ADRs:** [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0003](../adr/entropy/E0003-adaptive-range-coder.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)

## Goal

Implement the adaptive context-conditioned carry-safe range-coder backend with per-context adaptive token frequencies, smoothing/rescaling, raw bypass bits and streaming decode. Follow-up tests are written in [T-0010-T](T-0010-T-adaptive-range-coder-backend.md); this ticket changes production code only.

## Context

[E-ADR-0003](../adr/entropy/E0003-adaptive-range-coder.md) selects an adaptive range/arithmetic backend using the shared hybrid token representation and context IDs from [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md). It avoids static histogram header overhead and supports one-pass encoding; encoder/decoder frequency updates must match exactly. The backend implements the pure `EntropyBackend` protocol from T-0006.

## In scope

- `src/jpg_compress/entropy/range_coder.py`: adaptive range backend and carry-safe range coder primitives.
- Bit-level range stream and separate bypass stream framing; deterministic metadata.
- Pure symbol backend only; no pixel reads, context computation or mapper logic.
- Wire the `range` entropy ID into the existing single composition root (`cli/composition.py`) with `HybridTokenMapper`/`shared_causal`/range backend construction; other modules still must not construct concrete components.

## Requirements

- Implement the `EntropyBackend` protocol from T-0006: stable `backend_id = "range"`, `mapper_id = "hybrid_token"`, encoder lifecycle, `encode_symbol`, `encode_bypass`, `finish() -> (coder_metadata, payload)`, `start_decoder`, streaming `decode_symbol`, `decode_bypass`.
- Per-context adaptive token model over the small magnitude-token alphabet (8-bit `HybridTokenMapper` alphabet size 9; validate `0 <= symbol < alphabet_size`, `0 <= context < context_count`):
  - Initialize each context with a small smoothing distribution: all symbol frequencies `1` (total = `alphabet_size`).
  - After encoding/decoding each symbol, increment that symbol's frequency by 1; if total frequency reaches `4096`, rescale every frequency deterministically to `max(1, (frequency + 1) // 2)` so counts stay positive and bounded. Encoder and decoder perform identical update/rescale operations in the same order after each symbol.
  - No float arithmetic; frequencies/totals integer.
- Carry-safe range coder:
  - Use a deterministic carry-safe integer range/arithmetic coder (32-bit state/range with pending underflow/carry handling) that never loses carries, supports arbitrary symbol/context sequences, and flushes enough final bits for exact streaming decode.
  - Encode symbols using cumulative frequencies/total; decoder mirrors interval lookup and renormalization exactly. Truncated/overrun payloads and invalid metadata raise clear errors.
- Bypass bits per [E-ADR-0003](../adr/entropy/E0003-adaptive-range-coder.md):
  - Sign and mantissa bits supplied via `encode_bypass(value, nbits)` are stored in a separate raw bit-packed bypass stream (not entropy-coded), MSB-first with deterministic zero padding; `decode_bypass(nbits)` reads them in identical order and validates `nbits >= 0` and value range.
  - Payload framing deterministically separates the range-coded stream and bypass stream; coder metadata records everything needed to split/decode streams (backend ID, mapper ID, context count, alphabet size and stream lengths/bit counts as needed).
- Streaming decoder: `decode_symbol(context)` and `decode_bypass(nbits)` return one symbol/bits at a time without requiring future contexts or pixel buffers; `finish()` metadata + payload are deterministic bytes.
- Composition root wiring: resolve entropy ID `range` with the hybrid-token mapper and shared context model, validate unknown/mismatched IDs clearly before coding, and keep construction exclusively in the composition root per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md).
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Facade composition/metadata serialization, residual mappers/context model (T-0005), Golomb-Rice/rANS backends.
- Adaptive binary models for bypass bits (optional later per [E-ADR-0003](../adr/entropy/E0003-adaptive-range-coder.md)).
- Tests; tests belong to [T-0010-T](T-0010-T-adaptive-range-coder-backend.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Backend is pure, integer-only, implements the shared protocol, and keeps range/bypass streams deterministic and independent.

## Handoff

- Production code only; do not add or modify tests (tests are written in [T-0010-T](T-0010-T-adaptive-range-coder-backend.md)).
- Read [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0003](../adr/entropy/E0003-adaptive-range-coder.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; no imports from predictors/codecs/CLI/benchmark.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if stream framing or frequency details are ambiguous.
