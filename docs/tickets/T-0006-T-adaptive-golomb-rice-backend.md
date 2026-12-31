# T-0006-T — Tests for adaptive Golomb-Rice backend and backend protocol

- **Type:** tests
- **Depends on:** [T-0006](T-0006-adaptive-golomb-rice-backend.md)
- **Governing ADRs:** [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md)

## Goal

Add tests only for the pure `EntropyBackend` protocol and adaptive Golomb-Rice backend delivered by [T-0006](T-0006-adaptive-golomb-rice-backend.md).

## Context

These tests pin the baseline backend's symbol roundtrip, adaptive statistics, rescaling and pure backend boundary. Follow [testing standards](../standards/testing.md).

## In scope

- Unit tests for Golomb-Rice roundtrip, `k` derivation/clamps, bit packing and unary/remainder encoding behavior.
- Unit tests for `A`/`N` update/rescaling boundaries, context independence, long randomized streams and decoder validation errors.
- Unit tests for backend pure-interface constraints and rejection of bypass bits.
- Static checks for stable IDs/purity/package direction/ADR citations.

## Requirements

- **Unit tier (unmarked):**
  - Stable IDs are `backend_id = "golomb_rice"` and `mapper_id = "zigzag"`; metadata roundtrips context count and rejects invalid/corrupt metadata.
  - `k` derivation matches the documented smallest `k >= 0` with `(N << k) >= A` and clamp bounds over representative `A`/`N` values, with no float usage.
  - Unary quotient + MSB-first remainder encoding and padding follow the documented bitstream contract; encoding/decoding `m` values for varied `k` is exact.
  - Randomized symbol/context streams roundtrip exactly, including long streams crossing at least one `N >= 64` rescale boundary and multiple contexts with different statistics.
  - Encoder and decoder update `A`/`N` identically and rescale deterministically; corrupted/truncated payloads and invalid symbols/contexts raise clear errors.
  - `encode_bypass`/`decode_bypass` reject clearly; backend never touches pixels/contexts and has no I/O.
  - Backend behavior is covered against [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md) and facade symbol contract from [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md).
- **Static tier (`@pytest.mark.static`):**
  - Backend modules do not import predictors, codecs, CLI or benchmark; stable IDs are wire constants; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier:** none required.

## Out of scope

- Editing production code under `src/`.
- Testing facade composition, mapper/context models or other backends.
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` for residual/symbol streams, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
