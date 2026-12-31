# T-0002-T — Tests for canonical pixel buffer and causal neighborhood

- **Type:** tests
- **Depends on:** [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md)
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md)

## Goal

Add tests only for the canonical pixel buffer, G→R→B raster traversal and shared causal-neighborhood utility delivered by [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md).

## Context

These tests pin the shared causality foundation before predictors and context models consume it. They must follow [testing standards](../standards/testing.md): unit tests under `tests/unit/` mirroring source modules, static checks under `tests/static/`, integration tests only where real assets/tools are needed, shared `tests/factories` builders, strict markers and no hand-copied arrays.

## In scope

- Unit tests for the canonical buffer/channel conversion/traversal/neighborhood helpers.
- Static architectural checks if appropriate for shared helper/no-future-access boundaries.
- Test coverage of boundary/fallback behavior and batch/stream parity per [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md).
- Updates to test factories only if needed to support sentinel causal buffers.

## Requirements

- **Unit tier (unmarked):**
  - RGB ↔ canonical G→R→B conversion is lossless and channel order is exactly G, R, B at indices 0, 1, 2; shape/bit-depth validation rejects wrong inputs explicitly.
  - Traversal order is channel-major G→R→B and row-major raster within each plane, matching the required cursor/iterator contract.
  - Causal neighborhood extraction returns required offsets (left, north, north-west, north-east, two-north, two-left and arbitrary strictly causal offsets) from sentinel buffers; any current/future offset or later-channel read raises a clear error and never returns future data.
  - Batch/stream extraction equality holds for random images, tiny `1x1` and `2x2` images, single-row/column cases, and boundary positions.
  - Boundary/fallback policy returns the fixed fallback `1 << (bit_depth - 1)` for out-of-bounds spatial neighbors and preserves available previous-channel values per [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md) and [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
  - Pure helpers are deterministic and independent of caller/global state.
- **Static tier (`@pytest.mark.static`):**
  - Shared causal helper lives in `utils/` and does not import predictors, entropy, codecs, CLI or benchmark modules.
  - Modules implementing the decision cite governing ADR IDs in module docstrings, consistent with [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier:** none required for this ticket; no external tools or datasets needed.
- Use factories from `tests.factories` for seeded images and causal sentinel buffers; no detailed production edits, no test weakening, no silent skips.

## Out of scope

- Editing production code under `src/`.
- Testing predictors, entropy coders, containers, CLI or model artifacts.
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- Every test uses correct tier markers/guards and shared factories.

## Handoff

- Write tests only; follow [testing standards](../standards/testing.md) and do not edit production code, source, configs or ADRs.
- Place unit tests under `tests/unit/` mirroring the source module tree; use explicit parametrize `ids=`, `_passes`/`_fails` naming and precise assertions.
- Run the commands in Acceptance and report pass/fail with commands and evidence. If a test reveals a production bug or contract mismatch, leave or isolate the regression test and return a failure report with scenario, command, expected vs actual and the governing ADR link; never weaken tests or add skips.
