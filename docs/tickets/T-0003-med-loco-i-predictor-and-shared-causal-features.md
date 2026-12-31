# T-0003 — MED/LOCO-I baseline predictor and shared causal feature contract

- **Type:** implementation
- **Depends on:** [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md)
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Implement the classical MED/LOCO-I baseline prediction rule and the shared causal feature contract/builder that all ML predictors train and infer through. Follow-up tests are written in [T-0003-T](T-0003-T-med-loco-i-predictor-and-shared-causal-features.md); this ticket changes production code only.

## Context

The project requires a LOCO-I/MED baseline predictor and three ML predictors that share one target and feature contract so compression differences are attributable to model family rather than feature changes ([P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)). The shared feature builder must be built on the causal neighborhood from [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md) and support equal batch and streaming results; the formal predictor protocol, stable IDs and registry arrive in [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md).

## In scope

- `src/jpg_compress/predictors/loco_i.py`: MED/LOCO-I prediction over canonical causal neighbors.
- `src/jpg_compress/predictors/features.py`: shared causal feature contract and builder for batch and stream use.
- Pure prediction/feature helpers; no I/O, model loading, codec loop or entropy dependency.

## Requirements

- MED/LOCO-I baseline:
  - Use the standard causal neighbors from the shared helper: left `a`, north `b`, north-west `c`, north-east `d`.
  - Compute the fixed integer MED prediction with the standard LOCO-I rule (if `c >= max(a, b)` then `min(a, b)`; else if `c <= min(a, b)` then `max(a, b)`; else `a + b - c`), using the boundary fallback from [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md).
  - Clamp final prediction to `[0, (1 << bit_depth) - 1]` deterministically and define residual as `actual - predicted` per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
  - Provide scalar/stream prediction at a cursor and batch channel-plane prediction; both must produce identical integer predictions for the same canonical buffer including tiny `1x1`, `2x2` and edge images, and must never read current/future pixels or later channels ([C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md)).
- Shared feature contract and builder per [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md):
  - Target contract is the shared MED residual `actual_pixel - MED_prediction`; document this in the feature builder contract for later training/inference.
  - Feature families include causal spatial neighbors, local gradients/activity/variance, MED value, and previous-channel values available under progressive G→R→B order (G has spatial features only; R also has G; B also has G and R). Do not use current or future pixels, future rows or later channels.
  - Define a stable, documented feature vector order and dtype (integer values) that training and deployment inference share; the builder must expose the same feature names/order across predictors. A predictor ADR may select a subset/shape from this contract, but must not redefine causality or target.
  - Provide batch extraction for a channel plane and streaming extraction at a cursor with exact equality, including boundary handling via the shared causal helper. Batch extraction may vectorize but must not inspect current/future positions.
  - Handle unavailable previous channels explicitly (for G there are none; feature slots are documented constant/absent and never fabricated from future channels).
- Do not introduce float arithmetic in the deployed prediction path; MED and feature extraction are integer operations.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Formal predictor protocol, stable ID registry and generic fixed-point primitives (delivered by [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md)).
- ML predictor training/inference, residual mappers, context models, entropy coding, container and codec loop.
- Tests; tests belong to [T-0003-T](T-0003-T-med-loco-i-predictor-and-shared-causal-features.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- MED and feature builders are integer-only, strictly causal and provide batch/stream parity helpers for later tickets.

## Handoff

- Production code only; do not add or modify tests (tests are written in [T-0003-T](T-0003-T-med-loco-i-predictor-and-shared-causal-features.md)).
- Read [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; keep all causal extraction in the shared `utils/` helper and do not import entropy/codecs/CLI/benchmark.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if feature ordering or subset ownership is ambiguous.
