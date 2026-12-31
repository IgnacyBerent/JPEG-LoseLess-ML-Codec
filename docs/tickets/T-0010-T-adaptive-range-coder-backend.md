# T-0010-T — Tests for adaptive range-coder backend

- **Type:** tests
- **Governing ADRs:** [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0003](../adr/entropy/E0003-adaptive-range-coder.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)

## Goal

Add tests only for the adaptive context-conditioned range-coder backend delivered by [T-0010](T-0010-adaptive-range-coder-backend.md).

## Context

These tests validate carry safety, adaptive update/rescale symmetry, bypass stream separation and streaming decode. Follow [testing standards](../standards/testing.md).

## In scope

- Unit tests for range-coder symbol roundtrip, adaptive frequency updates/rescaling, carry-edge patterns and long randomized streams.
- Unit tests for bypass bits separation/order/padding and streaming decode behavior.
- Unit tests for metadata validation and corrupt/truncated stream errors.
- Static checks for purity/stable IDs/package direction/ADR citations.

## Requirements

- **Unit tier (unmarked):**
  - Stable IDs are `backend_id = "range"` and `mapper_id = "hybrid_token"`; metadata roundtrips context count/alphabet size/stream framing and rejects malformed metadata.
  - Symbol streams roundtrip exactly across single/multiple contexts, skewed and uniform token distributions, symbols across alphabet boundaries, and long randomized streams (thousands of symbols) per [E-ADR-0003](../adr/entropy/E0003-adaptive-range-coder.md).
  - Carry-sensitive sequences exercise range renormalization/underflow/carry paths without corruption; encoder and decoder update/rescale frequencies identically including crossing the `4096` total threshold.
  - Bypass bits roundtrip exactly via separate stream, including zero-length bits, arbitrary values/nbits, MSB-first ordering, zero padding and interleaving with symbol calls; bypass decoding does not alter range symbol state.
  - Streaming decoder consumes one symbol/bypass at a time; truncated/overrun payloads, invalid context/symbol/nbits and malformed metadata raise clear errors.
  - Behavior satisfies the pure `EntropyBackend` contract from [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md); backend never reads pixels or computes contexts.
  - Deterministic identical inputs/settings produce identical metadata and payload bytes; integer-only path.
- **Static tier (`@pytest.mark.static`):**
  - Backend modules do not import predictors/codecs/CLI/benchmark; stable IDs are wire constants; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):** tiny end-to-end encode/decode roundtrip for `loco_i` × `range` through the composition root/codec proves entropy ID `range` wiring and losslessness; never parallelize.

## Out of scope

- Editing production code under `src/`.
- Testing other backends; full benchmark matrix/results (T-0019/T-0020).
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` for streams, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
