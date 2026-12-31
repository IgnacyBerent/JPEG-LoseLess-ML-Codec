# T-0004-T — Tests for fixed-point primitives and predictor contract

- **Type:** tests
- **Depends on:** [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md)
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add tests only for deterministic fixed-point primitives, the `Predictor` protocol and the stable predictor registry/bundle contract delivered by [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md).

## Context

These tests pin the shared numeric path and component wiring contract used by all later predictors and the codec. Follow [testing standards](../standards/testing.md).

## In scope

- Unit tests for rounding, clamping, quantization/dequantization, saturation and accumulation helpers.
- Unit tests for predictor protocol batch/stream equality using MED and stub predictors, plus registry descriptor/unknown-ID behavior.
- Static checks for stable ID constants, package direction and ADR citations.
- Factory updates only if needed for predictor stubs/model descriptors.

## Requirements

- **Unit tier (unmarked):**
  - Rounding helper covers positive, negative, zero, exact ties and non-ties for right shifts/division by powers of two, and matches the documented round-half-away-from-zero rule from [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
  - Clamp/finalize helper maps out-of-range predictions to `0` and `(1 << bit_depth) - 1` and computes residual as `actual - predicted`; boundary values and saturation behavior are exact.
  - Quantize/dequantize helpers obey documented scale/rounding/tie rules and saturate where int32 storage is required; accumulation helpers preserve exact integer dot products and documented width/overflow behavior.
  - MED predictor ID is `loco_i`; protocol batch prediction equals streaming prediction on random, tiny and edge images and never reads future/current sentinel entries.
  - Stub predictor injected through the protocol receives the canonical buffer/cursor and returns a clamped integer prediction; protocol implementations do no I/O or buffer mutation.
  - Registry descriptors exist for exactly `loco_i`, `linear`, `gbdt`, `masked_cnn` with stable IDs, model-required flags and per-channel bundle contract flags; unknown IDs raise clear errors listing known IDs.
  - Registry returns descriptors/factories only; constructing concrete predictors remains composition-root responsibility per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) and [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md).
- **Static tier (`@pytest.mark.static`):**
  - Stable IDs are module-level `Final` wire constants, not derived from class names; modules cite governing ADRs and respect package direction from [coding standards](../standards/code.md).
- **Integration tier:** none required.

## Out of scope

- Editing production code under `src/`.
- Testing concrete ML predictors, entropy backends, containers or codec loop.
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories`, and never edit production code, configs or ADRs.
- Run the Acceptance commands and report pass/fail with commands/evidence. If production fails the contract, leave/isolate the regression test and return a failure report with expected vs actual and ADR link; do not weaken tests or add skips.
