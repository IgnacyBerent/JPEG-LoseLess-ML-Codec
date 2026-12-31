# T-0004 — Fixed-point primitives, predictor protocol and registry/bundle contract

- **Type:** implementation
- **Depends on:** [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md)
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Provide deterministic fixed-point/integer primitives, the codec-boundary `Predictor` protocol with batch and streaming prediction, and the stable predictor ID registry/bundle contract. Follow-up tests are written in [T-0004-T](T-0004-T-fixed-point-primitives-and-predictor-contract.md); this ticket changes production code only.

## Context

All deployed inference must be bit-identical between encoder and decoder and use the deterministic integer rule from [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md). [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) requires the codec to compose injected predictor and entropy components chosen by stable IDs; [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) distinguishes conceptual predictor methods from per-channel artifact bundles. This ticket formalizes the predictor boundary after T-0003's MED/features and provides shared numeric helpers for all later ML predictors.

## In scope

- `src/jpg_compress/predictors/base.py` (evolving the existing interface) and `src/jpg_compress/predictors/registry.py`.
- `src/jpg_compress/utils/fixedpoint.py` (or equivalent shared `utils/` module) for deterministic rounding/clamp/saturation/accumulation helpers.
- Adapting the T-0003 MED implementation to the formal protocol if needed; stable IDs and descriptor mapping for `loco_i`, `linear`, `gbdt`, `masked_cnn`.

## Requirements

- Fixed-point/integer primitives:
  - Provide shared deterministic helpers for clamping integers, rounding right-shifts/divisions by powers of two, signed Q-format quantization and dequantization, and wider integer dot-product accumulation. No floating point is required or allowed on the deployed inference path.
  - Document the exact rounding rule and tie behavior for signed values. Use round-half-away-from-zero: for `shift > 0`, `x >= 0 -> (x + (1 << (shift - 1))) >> shift`, `x < 0 -> -(((-x) + (1 << (shift - 1))) >> shift)`; `shift == 0` returns `x`. Implement and document saturation rules where int32 storage is required.
  - Provide a shared finalization helper implementing `predicted = clamp(round_integer(prediction), 0, (1 << bit_depth) - 1)` per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), with residual defined as `actual - predicted`.
  - Use explicit integer dtypes/accumulation widths (e.g., int64 accumulation) and document overflow assumptions; encoder batch and decoder sequential paths must call the same helpers.
- Predictor protocol at the codec boundary:
  - Define the injected `Predictor` protocol used by the codec loop: it receives the canonical reconstructed buffer (from [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md)) and a causal cursor and returns one clamped integer point prediction per subpixel; it must never own traversal, container handling, image loading or entropy coding.
  - Support streaming point prediction `predict(...)` at a cursor and batch channel-plane prediction `predict_channel(...)` (or equivalent documented names) so encoder batched and decoder sequential paths can be compared; both must produce identical integer predictions for the same image under the shared causality contract. Batch prediction must not read current/future pixels or later channels even when given a full array.
  - Predictions must be stateless with respect to past calls for the same image (or explicitly reset per image) and must not perform I/O, model loading or mutation of the reconstructed buffer.
- Stable predictor IDs and registry/bundle contract:
  - Stable wire IDs: `loco_i`, `linear`, `gbdt`, `masked_cnn` (`Final` constants, never derived from class names). Define a descriptor per ID with at least: stable ID, conceptual method, whether it requires a trained model bundle, model method layout key (`linear`/`gbdt`/`masked_cnn` per [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)), and factory resolution contract.
  - Provide a pure immutable registry/lookup API returning descriptors/factories; unknown predictor ID raises a clear error listing known IDs. The registry exposes descriptors but only the composition root constructs concrete predictors ([C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md)); `loco_i` requires no model, the three ML IDs require a per-channel G/R/B bundle.
  - Document the bundle contract expected from [T-0010](T-0010-model-artifact-bundle-infrastructure.md): one conceptual predictor ID resolves to one validated G/R/B bundle; no channel-identity feature is used by predictor methods ([P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)).
- Module docstrings cite governing ADR IDs and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Concrete ML training/inference (linear/GBDT/CNN), model artifact serialization/checksums and loading (T-0010), entropy coding, container and codec loop.
- Changing causal traversal/boundary semantics from [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md) or shared feature contract from [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md).
- Tests; tests belong to [T-0004-T](T-0004-T-fixed-point-primitives-and-predictor-contract.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- MED conforms to the formal predictor protocol/ID `loco_i`; registry returns stable descriptors and rejects unknown IDs clearly; shared rounding helper has a single documented tie rule.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0004-T](T-0004-T-fixed-point-primitives-and-predictor-contract.md)).
- Read [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; keep fixed-point helpers in shared `utils/` and predictor boundaries in `predictors/` without importing entropy/codecs/CLI/benchmark.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if protocol signatures or rounding semantics are ambiguous.
