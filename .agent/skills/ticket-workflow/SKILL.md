---
name: ticket-workflow
description: Execute numerically ordered codec tickets by pairing implementation and test subagent handoffs, looping on failures, closing branches, and removing completed tickets. Use when picking up a ticket ID from docs/tickets.
---

# Ticket workflow

## Trigger and inputs

Use this workflow when the user asks to work on a ticket ID (for example `T-0004` or `T-0004-T`) or to advance the ticket plan.

Required inputs before starting:

- the requested ticket ID (or select the next open ticket);
- the mutable [ticket index](../../../docs/tickets/README.md) and the ticket file under [docs/tickets/](../../../docs/tickets/README.md);
- every governing ADR linked from the ticket (start at the [ADR index](../../../docs/adr/README.md));
- all project standards: [standards index](../../../docs/standards/README.md), [coding standards](../../../docs/standards/code.md), [docstring standards](../../../docs/standards/docstrings.md) and [testing standards](../../../docs/standards/testing.md).

Ticket files are immutable descriptions. Never edit a ticket file to fit an implementation or to resolve ambiguity. The [ticket index](../../../docs/tickets/README.md) lists open tickets only; completed tickets and their index rows are removed on the same branch/merge request that implements them.

## Selection and numeric order

1. Read the [index](../../../docs/tickets/README.md) and pick the lowest-numbered open ticket. If the user named a ticket, verify it is the lowest-numbered open ticket; if not, stop and report that higher-numbered tickets must wait until lower-numbered ones are done.
2. Move strictly in ascending numeric order. Implementation tickets precede their paired `T-NNNN-T` test ticket; standalone test-infrastructure tickets have no `-T` ticket.
3. Never start a higher-numbered ticket ahead of a lower-numbered open ticket, and do not combine unrelated tickets.
4. Tickets have no explicit dependency metadata. If a ticket references a lower-numbered ticket file that no longer exists, assume that ticket is already implemented and proceed safely.

## Implementation handoff

Spawn one implementation subagent with the implementation ticket:

- The subagent reads the ticket, its linked ADRs and the standards (`docs/standards/*`) before editing.
- Scope is production code/configuration only for implementation tickets. Do not write new tests or modify test files (the sole exception is a standalone test-infrastructure ticket, whose scope is test infrastructure, configuration and CI). Do not modify ADRs, standards, other tickets or unrelated configs. T-0014 and T-0017 are allowed to run deterministic training and commit their method deployment artifacts within their ticket scope; [T-0020](../../../docs/tickets/T-0020-train-artifacts-and-full-benchmark.md) is the operational ticket for final artifact verification/refresh, benchmark results and report documentation.
- Cite governing ADR IDs in every module docstring implementing a decision, use relative Markdown links in documentation, and keep ADR rationale in the ADRs rather than duplicating it.
- Implement only the ticket's `In scope`/`Requirements`; respect `Out of scope`. Do not expand scope, refactor unrelated code or change fixed protocol values/grids/seeds.
- Run the existing checks listed in the ticket `Acceptance` (format, lint, type check, existing unit/static tests; integration only when the ticket calls for it and prerequisites exist).
- Report changed files, commands run and results, ADR citations, and any blockers using the handoff report format below. If the ticket or scope is ambiguous, stop and ask the user.

For a production implementation ticket, explicitly record that tests are deferred to the paired `-T` ticket.

## Testing handoff

After implementation is ready (or for a standalone `-T` request), spawn a separate testing subagent with the paired `-T` ticket:

- The subagent writes tests only, following [testing standards](../../../docs/standards/testing.md): place tests in the correct tier (`tests/unit/`, `tests/static/`, `tests/integration/`), use required markers (`static`, `integration`; unit unmarked), collection guards, shared `tests.factories`, explicit `ids=`, precise/exact assertions and guarded `skipif` reasons for missing optional tools/datasets/models.
- Never edit production code, source, configs, ADRs, standards or ticket files. Do not weaken assertions, add silent skips, or mark failures as expected.
- Run the relevant unit/static/integration commands from the ticket `Acceptance` (never pass `-n` for integration). Report pass/fail with exact commands and evidence.
- If the ticket specifies a **Checkpoint benchmark** (see T-0009-T, T-0011-T, T-0014-T and T-0020-T), run it after the test suite is green and before closeout:
  - adhere to the ticket's specified codec subset/checkpoint setup, verify losslessness, measure full `.mjc` size, bits per subpixel and encode/decode time with `time.perf_counter()`;
  - write temporary benchmark outputs only under `/tmp` (or inspect `results/` for the final T-0020-T verification); never commit temporary models/results, and never write outside the ticket's scope;
  - report exact commands, configurations, images and metrics in the testing handoff;
  - treat benchmark/performance failures or corrupt roundtrips like test failures: do not fix production code in the testing subagent; return a failure report through the bug loop.
  - committed deployment artifacts are owned by T-0014 (linear) and T-0017 (GBDT/masked CNN); final benchmark results/report remain T-0020 operational-ticket scope.

## Bug loop

1. If the testing subagent reports any failure, it returns a failure report with scenario, failing command, expected vs actual behavior and the relevant ADR link, and leaves/isolates the regression test in place.
2. Hand the failure report back to the implementation subagent to fix production code only. Do not let the testing subagent fix production code and do not let the implementation subagent weaken/delete tests.
3. Re-run the relevant tests/checks and repeat the implementation↔testing handoff until the `-T` ticket is green.
4. No weakening tests, no silent skips, no expected-failure markers for real defects. If the ticket scope/contract is ambiguous, if the ticket contradicts an ADR/standard, or the loop stalls on a design decision, stop and ask the user.

For a standalone test-infrastructure ticket, run its self-contained acceptance checks directly (it has no separate `-T` ticket).

## Closeout

Only after the implementation ticket and its paired `-T` ticket (or standalone ticket) are green, and any required checkpoint benchmark for that `-T` ticket has been run and reported (or its failures resolved through the bug loop):

1. Create branch `ticket/T-NNNN-<slug>` from the current accepted base (stack from the latest accepted ticket branch or `main`). Ensure the working tree contains only this ticket's accepted changes; checkpoint benchmark temp files stay under `/tmp` and must not be committed.
2. Commit implementation and tests separately with brief messages:
   - `T-NNNN: <brief what was implemented>`
   - `T-NNNN-T: add tests for <brief behavior>`
   - A standalone test-infrastructure ticket has only its test-infrastructure commit `T-NNNN: <brief what was implemented>`.
   Include affected ADR IDs in each commit body and link the ticket as appropriate.
3. Remove the completed ticket(s) on the same branch/merge request: delete the implementation and `-T` ticket file(s) and remove their rows from the [ticket index](../../../docs/tickets/README.md). Commit this removal in the same branch/merge request that implements the ticket — completed tickets must not be left behind in `docs/tickets/`.
4. Do not push unless the user explicitly asks. Reopened bugs are fixed and committed on the same branch; restore/reopen the ticket file and index row if needed and follow the bug loop again.

## Required handoff report format

Implementation subagent reports:

```text
Ticket: T-NNNN — <title>
Status: ready-for-tests | blocked | done | failed
Changed files: <paths>
Summary: <scope implemented, ADR IDs cited in module docstrings>
Commands run:
- `<command>` -> <pass/fail and key output>
Tests: not added/modified (deferred to T-NNNN-T; or standalone test-infrastructure scope)
Blockers/ambiguities: <none or details>
```

Testing subagent reports:

```text
Ticket: T-NNNN-T — <title>
Status: pass | fail
Test files changed: <paths and tiers>
Commands run:
- `<command>` -> <pass/fail and evidence>
Failures:
- <scenario> | command: <cmd> | expected: <...> | actual: <...> | ADR: <linked ADR ID in Markdown>
Checkpoint benchmark: <none, or checkpoint number/setup | command | images/lossless status | size/bits_per_subpixel/encode/decode timing summary | output path>
Production edits: none
Notes/skips: <explicit reasons or none>
```

## Stop conditions

Stop and ask the user (do not guess, weaken tests, expand scope or silently skip) when:

- the requested ticket is out of numeric order (a lower-numbered ticket is still open);
- the ticket, ADR or standard is ambiguous/contradictory or requires a scope/protocol change;
- a test fails after implementation attempts and the fix requires changing the ticket contract, tests or ADRs;
- required inputs such as external tools, Kodak dataset, model artifacts or optional `models` group/torch are missing and the ticket cannot be completed honestly;
- closeout would require pushing, rewriting ticket files, or editing files outside the ticket's allowed scope.

## ADR traceability

Maintain traceability everywhere: production code module docstrings cite governing ADR IDs as plain text (for example `C-ADR-0002`); tickets and Markdown docs link ADRs relatively with ADR IDs as link text (for example [C-ADR-0002](../../../docs/adr/core/C0002-causal-traversal-and-channel-order.md)); commit bodies include affected ADR IDs; ticket index links work to ticket files. Never rename stable component IDs or protocol values without an ADR/container version decision.
