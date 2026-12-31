# T-0006 — Adaptive Golomb-Rice backend and pure EntropyBackend protocol

- **Type:** implementation
- **Depends on:** [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md)
- **Governing ADRs:** [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md)

## Goal

Define the pure `EntropyBackend` protocol shared by all entropy backends and implement the adaptive context-conditioned Golomb-Rice baseline backend using the shared `ZigzagMapper`. Follow-up tests are written in [T-0006-T](T-0006-T-adaptive-golomb-rice-backend.md); this ticket changes production code only.

## Context

[E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md) selects adaptive Golomb-Rice as the benchmark-baseline backend. [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md) requires JPEG-LS-style per-context `A`/`N` running statistics, adaptive `k`, deterministic clamps/rescaling and identical encoder/decoder updates, implemented as a pure backend that never reads pixels. [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md) keeps context/mapper logic outside the backend.

## In scope

- `src/jpg_compress/entropy/base.py`: add the pure `EntropyBackend` protocol (keep existing exports coherent).
- `src/jpg_compress/entropy/golomb_rice.py`: adaptive context-conditioned Golomb-Rice backend.
- Bitstream packing/reading helpers local to the backend (or shared entropy-only utility).

## Requirements

- Pure `EntropyBackend` protocol contract:
  - Attributes: stable `backend_id: str` and `mapper_id: str` wire values; Golomb-Rice uses `backend_id = "golomb_rice"` and `mapper_id = "zigzag"`.
  - Encoder lifecycle: `start_encoder(context_count: int, alphabet_size: int) -> None` resets all state; `encode_symbol(symbol: int, context: int) -> None`; `encode_bypass(value: int, nbits: int) -> None` (Golomb-Rice rejects bypass calls clearly because it has no bypass stream); `finish() -> tuple[bytes, bytes]` returns `(coder_metadata, payload)`.
  - Decoder lifecycle: `start_decoder(coder_metadata: bytes, payload: bytes) -> None` resets and validates metadata; `decode_symbol(context: int) -> int` streams; `decode_bypass(nbits: int) -> int` rejects clearly for Golomb-Rice.
  - Backends never read pixel buffers, compute contexts or own mapper logic; they accept only symbols/context IDs and return symbols/bitstream state. Validate context/symbol ranges and raise clear errors.
  - Metadata is deterministic and self-describing enough for decode (backend ID, mapper ID, context count); identical inputs/settings produce identical metadata and payload bytes.
- Adaptive Golomb-Rice backend per [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md):
  - Per context maintain `A[ctx]`, `N[ctx]` initialized to `A=1`, `N=1`.
  - Derive `k` deterministically as the smallest integer `k >= 0` such that `(N << k) >= A` (equivalent to `ceil(log2(A/N))` clamped to a documented deterministic range, e.g. `0..12`); no logarithms/floats.
  - Encode each non-negative mapped symbol `m` (from `ZigzagMapper`) as unary quotient `q = m >> k` written as `q` zero bits followed by one `1` bit, then the `k` low bits of `m` written MSB-first; `k = 0` writes no remainder. Pack bits MSB-first with deterministic zero padding in the final byte.
  - Update after coding each symbol identically in encoder and decoder: `A[ctx] += m`, `N[ctx] += 1`; when `N[ctx] >= 64`, rescale deterministically (`A = max(1, A // 2)`, `N = max(1, N // 2)`) so encoder/decoder never drift. Document exact order of prediction/update.
  - Accums are integer-only, bounded by rescaling and independent per context; decoder must reject truncated/overrun streams and invalid metadata.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Facade composition, residual mapper implementation, context model/bias correction (already in T-0005), range coder and rANS backends.
- Run mode/MELCODE alphabet extension (not required initially per [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md)).
- Tests; tests belong to [T-0006-T](T-0006-T-adaptive-golomb-rice-backend.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Backend implementation is pure (no pixel/context logic), exposes stable IDs and runs the documented A/N update and rescale policy in both encoder and decoder.

## Handoff

- Production code only; do not add or modify tests (tests are written in [T-0006-T](T-0006-T-adaptive-golomb-rice-backend.md)).
- Read [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; keep backend pure and independent from predictors/codecs/CLI/benchmark.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if bit packing or threshold details are ambiguous.
