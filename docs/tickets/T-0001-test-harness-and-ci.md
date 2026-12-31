# T-0001 — Test harness, markers, collection guards, factories and CI split

- **Type:** tests
- **Depends on:** none
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)

## Goal

Establish the project test harness and CI split exactly as required by [testing standards](../standards/testing.md): tier directories, strict markers and collection guards, the shared `tests/factories` facade, and a fast required CI job plus an optional/manual integration job. This is a standalone test-infrastructure ticket: no production code and no follow-up test ticket.

## Context

The repository currently has only `tests/test_container.py` and a single CI job that runs `uv run pytest`. [testing standards](../standards/testing.md) requires three tiers (`tests/unit/`, `tests/static/`, `tests/integration/`), markers `static` and `integration` with unit tests unmarked, tier collection guards, shared deterministic factories, and CI split into a fast required job (default dependencies, static + unit) and an optional/manual integration job. [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md) define the layout, typing and ADR-citation rules every later ticket must follow.

## In scope

- `pyproject.toml` pytest configuration: register `static` and `integration` markers with descriptions; keep `--strict-markers`, `--strict-config`, `--random` and `testpaths = ["tests"]`.
- `tests/unit/`, `tests/static/`, `tests/integration/` package layout and per-tier `conftest.py` guards.
- Move the existing container unit test into `tests/unit/format/test_container.py` without weakening it.
- `tests/factories/` package facade with deterministic builders per [testing standards](../standards/testing.md).
- `.github/workflows/ci.yml`: required fast job and optional/manual integration job.
- Small harness/factory smoke tests if useful to prove the scaffold works.

## Requirements

- Register markers `static` and `integration`; unit tests remain unmarked. Every static test must carry `@pytest.mark.static`; every integration test must carry `@pytest.mark.integration`.
- Collection guards in `tests/static/conftest.py`, `tests/integration/conftest.py` and `tests/unit/conftest.py` must fail the run with a clear message when a test is in the wrong tier: static fails unmarked tests or non-static markers; integration fails unmarked tests or non-integration markers; unit fails tests carrying `static` or `integration`.
- Do not import optional dependencies such as `torch` at test-module import time without a visible guarded skip. Optional tools/assets use `pytest.mark.skipif(..., reason=...)` with explicit reasons; no silent `if` skips.
- `tests/factories/__init__.py` must be the import facade for deterministic factories covering:
  - seeded images and signed residual streams with explicit shape, seed and canonical G→R→B channel order (default seed 42 where the protocol requires it, overridable for seed-handling tests);
  - causal buffers with sentinel values in current/future positions so later tests can detect future-pixel or later-channel reads per [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md);
  - valid raw `.mjc` container headers/bytes with matching payload length and CRC32 and overridable fields for corruption tests per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md);
  - tiny valid model-bundle metadata/hashes and fake or tiny per-channel artifacts with mismatch variants per [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md);
  - deterministic temporary PPM files under `tmp_path`.
- Factories derive related fields from one source of truth (payload length/CRC from payload bytes, channel hashes from bytes) and never build internally inconsistent objects as their default. Share common helpers rather than duplicating them.
- Update CI: the required fast `checks` job uses default dependencies (`uv sync --frozen`) and runs `ruff format --check .`, `ruff check .`, `mypy src tests`, static scans (`uv run pytest --random -m static`) and unit tests (`uv run pytest --random -m "not integration and not static"`). It must not install the `models` dependency group or PyTorch.
- Add an optional/manual integration job gated to `workflow_dispatch` or an `integration` pull-request label, running `uv run pytest --random -m integration -v` without `-n`. Missing tools/datasets/torch are handled by test-level `skipif` with explicit reasons.
- Follow [testing standards](../standards/testing.md) tier rules and [coding standards](../standards/code.md) for lint, typing and import layout.

## Out of scope

- Any production change under `src/jpg_compress/`.
- New production behavior tests beyond harness/factory smoke coverage.
- PyTorch installation in default CI or model training.
- Creating later tickets' unit/static/integration tests.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m static` collects/runs without unmarked-marker failures.
- `uv run pytest --random -m "not integration and not static"` passes, including the moved container unit test.
- `uv run pytest --random --collect-only -m integration` completes without collection errors and without importing optional dependencies unguarded.
- CI workflow shows a fast default-dependency job for format/lint/mypy/static/unit and a separate optional/manual integration job.

## Handoff

- Work on test infrastructure, test configuration and CI only: allowed paths are `pyproject.toml`, `.github/workflows/ci.yml`, `tests/`; do not edit production code under `src/`, project runtime dependencies, ADRs or standards.
- Read [testing standards](../standards/testing.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md) before editing.
- Keep imports absolute and inside the configured package direction; do not add tooling or dependencies beyond the existing project configuration.
- Report changed files, commands run and their results in the handoff format defined in [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). If the requirement is ambiguous, stop and ask the user rather than inventing conventions.
