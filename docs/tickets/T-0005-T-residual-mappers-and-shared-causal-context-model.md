# T-0005-T — Tests for residual mappers and shared causal context model

- **Type:** tests
- **Depends on:** [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md)
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)

## Goal

Add tests only for residual mappers, the shared causal context model and optional causal bias correction delivered by [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md).

## Context

These tests pin the symbol representation and context/bias behavior shared by all entropy backends. Follow [testing standards](../standards/testing.md) and use factories for residual streams and causal buffers.

## In scope

- Unit tests for Zigzag and HybridToken mapper invertibility/alphabet/validation.
- Unit tests for context model causality, quantization/ID formula, batch/stream parity and boundary handling.
- Unit tests for optional bias correction update/inversion/rescaling and encoder/decoder symmetry.
- Static checks for stable IDs/package direction/ADR citations.

## Requirements

- **Unit tier (unmarked):**
  - Zigzag mapping matches `0, -1, 1, -2, 2, ...` ordering for representative signed residuals and inverse identity over supported range.
  - HybridToken mapping matches token/sign/mantissa definition from [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), including zero, positive/negative powers of two, maximum 8-bit residual magnitude, exact inverse, alphabet size 9, and clear errors for invalid inputs.
  - Context IDs follow `D1=d-b, D2=b-c, D3=c-a`, dead zone ±2 quantization and `0..26` formula; identical contexts result for identical causal neighborhoods; tiny images and edges use shared fallback.
  - Sentinel current/future/later-channel values never affect contexts; changing them does not change earlier contexts, satisfying [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md).
  - Batch context computation equals streaming context computation on random and edge images.
  - Bias correction disabled by default; when enabled, `adjusted`/decoded raw residual inversion is exact, per-context running estimate follows documented integer rounding from [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), updates happen in identical order, rescaling boundaries do not desynchronize, and resetting per image clears state.
  - Mappers carry no statistical state; context/bias functions are deterministic and integer-only.
- **Static tier (`@pytest.mark.static`):**
  - Shared context model uses shared `utils/` causal helpers, does not import predictors/codecs/CLI/benchmark, and cites governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
  - Stable context-model ID is a wire constant.
- **Integration tier:** none required.

## Out of scope

- Editing production code under `src/`.
- Testing entropy backend bitstreams or facade metadata; those belong to later tickets.
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories`, and never edit production code, configs or ADRs.
- Run the Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate the regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
