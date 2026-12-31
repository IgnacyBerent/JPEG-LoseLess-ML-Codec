# T-0011-T — Tests for static context-conditioned rANS backend

- **Type:** tests
- **Governing ADRs:** [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0002](../adr/entropy/E0002-context-conditioned-rans.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)

## Goal

Add tests only for the static context-conditioned rANS backend delivered by [T-0011](T-0011-static-context-conditioned-rans-backend.md).

## Context

These tests pin rANS state/roundtrip behavior, deterministic normalized table serialization, reverse encode/forward decode and bypass stream separation. Follow [testing standards](../standards/testing.md).

## In scope

- Unit tests for table normalization, deterministic metadata serialization and validation.
- Unit tests for rANS roundtrip across contexts and alphabets, streaming decode and bypass stream behavior.
- Unit tests for malformed metadata/tables/payloads and moderate context limits.
- Static checks for purity/stable IDs/package direction/ADR citations.

## Requirements

- **Unit tier (unmarked):**
  - Stable IDs are `backend_id = "rans"` and `mapper_id = "hybrid_token"`; metadata roundtrips all decode parameters and rejects unknown schema/IDs, invalid context/alphabet counts and tables not summing to the power-of-two total per [E-ADR-0002](../adr/entropy/E0002-context-conditioned-rans.md).
  - Normalization gives every alphabet symbol at least frequency 1 and sums exactly to total; largest-remainder distribution/tie-break is deterministic and identical for repeated runs/context orders.
  - Table serialization is deterministic and compact; corrupted/truncated metadata fails clearly before symbol decoding.
  - Token/context sequences roundtrip exactly for single/multiple contexts, skewed/uniform distributions, zero-occurrence symbols, alphabet boundaries and long randomized streams; encoder reverse-order/decoder forward-order behavior is exercised.
  - Bypass bits roundtrip via separate stream with MSB-first order, zero padding, arbitrary values/nbits and interleaved symbol/bypass calls; bypass operations do not alter rANS state.
  - Streaming `decode_symbol`/`decode_bypass` work incrementally; truncated/overrun payloads and invalid context/symbol error clearly.
  - Compressed coder metadata table bytes are included in backend metadata output (not hidden) per [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md).
  - Deterministic identical inputs/settings produce identical metadata and payload bytes; integer-only path and pure `EntropyBackend` boundary from [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md).
- **Static tier (`@pytest.mark.static`):**
  - Backend modules do not import predictors/codecs/CLI/benchmark; stable IDs are wire constants; docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Tiny end-to-end encode/decode roundtrip for `loco_i` × `rans` through the composition root/codec proves entropy ID `rans` wiring and losslessness; never parallelize.
  - **Checkpoint 2 benchmark (`loco_i` × 3 entropies):** after all tests are green, run a temporary benchmark on 1–2 dataset images for `loco_i` paired with `golomb_rice`, `range` and `rans`. Measure full `.mjc` size, bits per subpixel, encode/decode time with `time.perf_counter()`, verify lossless roundtrips, and report results in the testing handoff. Write temporary outputs only under `/tmp`; do not commit results or models.

## Out of scope

- Editing production code under `src/`.
- Testing other backends; committed benchmark results (T-0020).
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` for streams, and never edit production code, configs or ADRs.
- Run the Checkpoint 2 benchmark after the test suite is green; report exact commands/setup, losslessness and metrics in the testing handoff. Temporary benchmark artifacts only (`/tmp`), no committed results.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
