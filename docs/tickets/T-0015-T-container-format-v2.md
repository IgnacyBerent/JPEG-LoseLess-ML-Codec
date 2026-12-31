# T-0015-T — Tests for container v2 format and strict validation

- **Type:** tests
- **Depends on:** [T-0015](T-0015-container-format-v2.md)
- **Governing ADRs:** [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md)

## Goal

Add tests only for container v2 serialization, header fields, coder metadata section and strict pre-decode validation delivered by [T-0015](T-0015-container-format-v2.md).

## Context

These tests pin the self-describing container format and ensure corrupt/incompatible files fail before decode. Follow [testing standards](../standards/testing.md); use container header/raw-byte factories and avoid duplicating binary construction in each test.

## In scope

- Unit tests for valid v2 roundtrip, determinism, model references, coder metadata and all invalid header/file cases.
- Static checks for format-layer isolation/ADR citations.
- Factory updates to container factory for v2 fields/overrides and matching raw bytes/CRC.

## Requirements

- **Unit tier (unmarked):**
  - Valid v2 `write_container`→`read_container` roundtrip preserves width/height/channels/bit_depth, predictor/context_model/entropy IDs, model reference fields, coder metadata bytes, payload bytes, payload length and CRC per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md).
  - Deterministic write: identical inputs produce byte-identical files; metadata section/payload framing exact, no hidden trailing bytes; `loco_i` requires absent model fields, ML predictors require complete method/version/lowercase 64-hex hash matching predictor method.
  - Validation rejects with specific errors: bad magic, version != 2 (including v1), truncated/oversized header, invalid UTF-8/JSON, missing/duplicate/unknown header keys, wrong types/booleans as ints, zero/negative dimensions, unsupported channels/bit depth, empty/unknown predictor/context/entropy IDs, partial/mismatched/invalid model reference/hash, negative/mismatched coder metadata/payload lengths, trailing bytes, truncated metadata/payload and CRC mismatch (preserving clear CRC error text containing `Suma kontrolna`).
  - All validation errors occur before payload decoding and leave no silent fallback/default; `read_container` does not reinterpret corrupt data.
  - Encoding/decoding error branches cover [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) deterministic serialization and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) model-reference validation.
- **Static tier (`@pytest.mark.static`):**
  - `format/` container modules do not import predictor/entropy/codec implementations; module docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier:** container integration with codec is covered by later codec/CLI tickets; no external tools required here.

## Out of scope

- Editing production code under `src/`.
- Testing entropy metadata contents or model bundle internals.
- Testing codec loop/CLI/benchmark.
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` container builders, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
