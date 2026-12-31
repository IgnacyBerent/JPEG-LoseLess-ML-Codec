# T-0003-T — Tests for MED/LOCO-I baseline and shared causal features

- **Type:** tests
- **Depends on:** [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md)
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add tests only for the MED/LOCO-I baseline predictor and the shared causal feature builder/contract delivered by [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md).

## Context

These tests pin the shared prediction/feature baseline used by all ML predictors and the benchmark baseline predictor. Follow [testing standards](../standards/testing.md) for tiers, factories, markers and assertion quality.

## In scope

- Unit tests for MED rule, residual recomputation, clamping and batch/stream parity.
- Unit tests for the shared feature builder: feature families/order, channel availability, boundary values, batch/stream parity and no-future-read protection.
- Static checks if needed to enforce integer-only/causal module boundaries.
- Factory updates only if needed for seeded canonical images/residuals.

## Requirements

- **Unit tier (unmarked):**
  - MED cases cover all three branches (`c >= max(a,b)`, `c <= min(a,b)`, linear `a+b-c`) and clamping at 0 and `(1 << bit_depth) - 1` per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
  - Residual contract equals `actual - predicted`; prediction uses only causal values from the shared neighborhood helper and boundary fallback.
  - Tiny `1x1`, `2x2`, single-row and edge images match the documented boundary policy from [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md).
  - Batch channel prediction equals streaming predictions pixel-for-pixel on random and edge images.
  - Feature builder exposes the documented shared feature order/families (spatial neighbors, gradients/activity/variance, MED value, previous channels), uses target contract `actual - MED`, and gives G only spatial features, R G+spatial, B G+R+spatial with no future pixels/rows/channels.
  - Sentinel buffers prove sentinel current/future values never enter predictions or features; mutation of future values must not change earlier outputs.
  - Batch feature extraction equals streaming extraction on random and tiny/edge images.
  - Feature builder and MED contain no float computation in deployed prediction path.
- **Static tier (`@pytest.mark.static`):**
  - Module docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
  - Predictor/feature modules respect package direction and do not import entropy, codecs, CLI or benchmark.
- **Integration tier:** none required.

## Out of scope

- Editing production code under `src/`.
- Testing ML training/inference, entropy backends, container or codec loop.
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories`, and never edit production code, configs or ADRs.
- Run the Acceptance commands and report pass/fail with commands and evidence. On failure, leave/isolate regression coverage and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md), including expected vs actual and ADR link; do not weaken tests or add skips.
