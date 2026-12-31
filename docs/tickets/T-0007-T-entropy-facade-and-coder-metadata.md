# T-0007-T — Tests for entropy facade and coder metadata

- **Type:** tests
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md)

## Goal

Add tests only for the entropy facade composition, streaming residual API and coder metadata serialization delivered by [T-0007](T-0007-entropy-facade-and-coder-metadata.md).

## Context

These tests pin the injected facade contract and the metadata needed by the container/codec loop. Follow [testing standards](../standards/testing.md).

## In scope

- Unit tests for facade DI/compatibility validation and encode/decode residual streaming across mappers/context/backends using stubs and real components.
- Unit tests for bias correction integration, metadata determinism/validation and lifecycle errors.
- Static checks for composition boundary/package direction/ADR citations.
- Factory updates only if needed for fake backends/mappers/metadata.

## Requirements

- **Unit tier (unmarked):**
  - Facade accepts injected mapper/context/backend and rejects mismatched backend `mapper_id`/mapper or missing/invalid component IDs clearly per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) and [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md).
  - Stub backend/mapper/context calls verify facade maps residuals through the injected mapper, passes token/symbol and bypass bits in the required order for hybrid vs zigzag mappers, and invokes context computation with the reconstructed buffer/cursor (no future access sentinel check).
  - Streaming encode/decode residual roundtrip is exact for representative residuals, multiple contexts and the available Golomb-Rice+zigzag composition; mapper/backend compatibility validation for range+hybrid and rANS+hybrid is covered with stub backends here, while real range/rANS facade integration is tested in T-0010-T/T-0011-T, satisfying [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md).
  - Optional bias correction applies/inverts identically on encoder/decoder across shared context updates and resets per image; disabled mode leaves residuals unchanged.
  - Coder metadata contains schema version, stable context/mapper/backend IDs and backend metadata; deterministic bytes for identical inputs/settings; decoder validates version/IDs/compatibility and rejects corrupt/truncated metadata before decode.
  - `finish`/lifecycle misuse (decode before start, double finish, missing metadata) raises clear errors; metadata bytes account for backend tables per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md).
  - Batch context helper equals facade streaming contexts; decoder/encoder numeric path is deterministic and integer-only per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
- **Static tier (`@pytest.mark.static`):**
  - Facade does not construct concrete components/backends, imports no predictors/codecs/CLI/benchmark; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier:** later container/codec integration tests cover full composition; none required here unless useful for real backends (unit enough).

## Out of scope

- Editing production code under `src/`.
- Testing container v2 framing, codec loop, CLI or benchmark.
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories`, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
