# T-0017-T — Tests for CLI compress/decompress wiring and error handling

- **Type:** tests
- **Depends on:** [T-0017](T-0017-cli-compress-decompress.md)
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md)

## Goal

Add tests only for CLI `compress`/`decompress` parsing, wiring, model resolution and handled error behavior delivered by [T-0017](T-0017-cli-compress-decompress.md).

## Context

These tests pin the user-facing command contract and exit/stderr behavior. Follow [testing standards](../standards/testing.md): mock codec/I/O at use sites in unit tests; use real tiny files/tools in integration tests with guarded skips.

## In scope

- Unit tests for parser defaults/choices/help, argument validation, handled errors/exit codes and stderr messages.
- Unit tests with mocked compression/decompression/composition calls verifying options (`--predictor`, `--entropy`, `--model`, `--models-root`) flow through correctly.
- Integration tests for real CLI/tiny PPM/PNG compress/decompress roundtrip and corrupt/missing-model failures, guarded for tools/models.
- Static checks for CLI print boundary/package direction/ADR citations.

## Requirements

- **Unit tier (unmarked):**
  - Parser/commands accept existing and documented options: `compress input -o output.mjc [--predictor loco_i|linear|gbdt|masked_cnn] [--entropy rans|range|golomb_rice] [--model PATH] [--models-root PATH]`; `decompress input.mjc -o output.{png,ppm} [--models-root PATH]`; defaults are `loco_i`, `rans`, `models`; unknown IDs/extensions reported clearly.
  - Mocked entry orchestration forwards predictor/entropy/model/models-root correctly and writes outputs via T-0016 wrappers; decompress never requires predictor/entropy options and derives them from container header.
  - Handled failures return exit code `1` with concise stderr and no traceback: missing input file, unsupported output extension, unknown predictor/entropy, invalid/missing/mismatched model bundle, missing torch for masked CNN (message mentions `uv sync --group models`), corrupt container/CRC, decode bounds error; argparse usage errors exit `2`.
  - Output is not left as a partial/corrupt file after validation/decode failure when temp/atomic behavior is required.
  - `--model` misuse with `loco_i` or invalid bundle path errors clearly; ML default bundle resolution uses models root and validates metadata/hash per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md) and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md).
  - CLI only wires through composition root per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md); no concrete backend/predictor construction in parser code.
- **Static tier (`@pytest.mark.static`):**
  - Print/exit boundaries limited to CLI/benchmark entry modules; composition-only construction respected; CLI/module docstrings cite governing ADR IDs per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Real `main`/CLI invocation on tiny factory PPM (and PNG when ffmpeg available, guarded explicit skip reason) compress→decompress with `loco_i` and selectable entropy preserves exact pixels and exit code 0; corrupt `.mjc` exits 1; missing ML bundle exits 1 with clear stderr. Never parallelize.

## Out of scope

- Editing production code under `src/`.
- Testing actual codec/entropy internals (covered by T-0016-T etc.).
- Benchmark matrix or full training; adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- `uv run pytest --random -m integration -v` passes or skips optional cases with visible reason.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` for PPM/images/containers, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
