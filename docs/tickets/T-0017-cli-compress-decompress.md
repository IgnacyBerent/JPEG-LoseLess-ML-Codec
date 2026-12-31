# T-0017 — CLI compress/decompress wiring and error handling

- **Type:** implementation
- **Depends on:** [T-0016](T-0016-codec-loop-composition-and-image-io.md)
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md)

## Goal

Wire the `jpg-compress compress` and `decompress` CLI commands to the T-0016 composition root/codec/image I/O with clear validation, exit codes and error messages. Follow-up tests are written in [T-0017-T](T-0017-T-cli-compress-decompress.md); this ticket changes production code only.

## Context

Existing `src/jpg_compress/cli/main.py` only parses arguments and calls placeholder `compress_file`/`decompress_file`; [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) requires CLI options/config to build concrete components at the composition root; [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md) requires CLI documentation/errors to make model artifact lookup explicit; [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) optional torch models group errors must be clear.

## In scope

- `src/jpg_compress/cli/main.py`: command parsing/validation/wiring and handled error reporting for `compress`/`decompress` (retain `benchmark` subcommand behavior for T-0018).
- `src/jpg_compress/__main__.py` and CLI entry behavior (`main(argv=None) -> int` or compatible sys.exit wiring) so console script and module execution both propagate exit status.
- Update CLI help text for predictor/entropy/model options and models-group requirement.

## Requirements

- `compress` command:
  - Input image path supports `.png` and `.ppm` via T-0016 lossless I/O; `-o/--output` `.mjc` path required.
  - `--predictor` stable ID default `loco_i`, accepts `loco_i`, `linear`, `gbdt`, `masked_cnn`; unknown ID rejected clearly before I/O/coding.
  - `--entropy` stable ID default `rans`, accepts `rans`, `range`, `golomb_rice`; unknown ID rejected clearly.
  - `--model` optional path to a validated model bundle directory for ML predictors; if omitted resolve `models/<method>/v1` under `--models-root` (default `Path("models")`). Reject missing/invalid/mismatched bundle clearly; reject `--model` with `loco_i` clearly or ignore only if documented? Choose explicit clear rejection.
  - Add `--models-root` option (default `Path("models")`) available to compress/decompress for artifact lookup; document models group requirement for masked CNN.
- `decompress` command:
  - Input `.mjc` path and `-o/--output` image path (`.png`/`.ppm`) required; predictor/context/entropy/model reference are read from the validated v2 header; ML predictors load matching bundle from `--models-root` (default `Path("models")`) and verify method/version/hash before decoding.
  - Writes output losslessly via T-0016 I/O; does not leave a misleading/partial output on validation/decode failure (use temporary file/atomic replace or equivalent).
- Error handling and exit codes:
  - `main(argv: list[str] | None = None) -> int` (or compatible console entry wrapper) returns `0` on success, `1` on handled runtime errors after printing one concise message to stderr with no Python traceback, and argparse usage errors retain exit code `2`.
  - Handled errors include missing/unreadable input, unsupported input/output extension, unknown component IDs, missing/invalid/mismatched model bundle/hash, torch missing for masked CNN (message mentions `uv sync --group models`), corrupt/invalid container, failed image/tool conversion and decode bounds errors. Unexpected programmer errors should not be silently swallowed.
  - No `print` in library modules; CLI/benchmark entry modules are the allowed print boundary per [coding standards](../standards/code.md). Do not expose tracebacks or shell out unsafely.
- Preserve `benchmark` subcommand existing CLI arguments/behavior until T-0018 extends it; update help text without breaking existing options.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Codec loop/container/image I/O/composition internals (T-0016) and model artifact internals (T-0010).
- Benchmark matrix expansion (T-0018), training CLI/entrypoint (T-0014/T-0019).
- Tests; tests belong to [T-0017-T](T-0017-T-cli-compress-decompress.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- `uv run jpg-compress compress --help` and `decompress --help` show documented options; handled failures return exit code 1 with concise stderr and no traceback.

## Handoff

- Production code only; do not add or modify tests (tests are written in [T-0017-T](T-0017-T-cli-compress-decompress.md)).
- Read [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; CLI composes through T-0016 composition root and does not construct concrete codec/predictor/entropy internals directly.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if option names or exit-code handling are ambiguous.
