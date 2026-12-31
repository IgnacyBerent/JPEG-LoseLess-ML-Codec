# Ticket index and workflow

This directory is the dependency-ordered implementation plan for the lossless
image codec. Each ticket is a self-contained description of one task with its
governing decisions, scope, requirements, acceptance criteria and handoff rules.

## Conventions

- **Ticket files are immutable descriptions.** Do not rewrite a ticket file to
  match an implementation gap or to change scope. If a ticket is ambiguous or
  wrong, stop and ask the user rather than silently changing it.
- **This README lists open tickets.** Any ticket left in this directory or
  index is still to be done; there are no status or branch columns. Completed
  tickets are removed rather than marked.
- **Ticket format:** `T-NNNN-<kebab-slug>.md` for implementation tickets and
  `T-NNNN-T-<kebab-slug>.md` for their paired follow-up test tickets. Each
  ticket has `# T-NNNN — <title>`, metadata bullets (`Type`, `Depends on`,
  `Governing ADRs`) and sections `Goal`, `Context`, `In scope`, `Requirements`,
  `Out of scope`, `Acceptance`, `Handoff`.
- **Paired test tickets:** every implementation ticket has a paired `-T` test
  ticket except [T-0001](T-0001-test-harness-and-ci.md), which is standalone
  test infrastructure (its scope is tests/configuration/CI, not production code).
  [T-0019](T-0019-train-artifacts-and-full-benchmark.md) has verification ticket
  [T-0019-T](T-0019-T-train-artifacts-and-full-benchmark.md). Implementation
  tickets write production code/config only and add no new tests; tests are
  written only by the follow-up `-T` ticket (the exception is T-0001's
  test-infrastructure scope).
- **Links:** all links are relative Markdown links. Every ADR reference links
  its file with the ADR ID as link text, for example
  [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md). See
  the [ADR index](../adr/README.md), [coding standards](../standards/code.md),
  [docstring standards](../standards/docstrings.md) and
  [testing standards](../standards/testing.md).
- **Removal on completion:** an implemented ticket (and its paired `-T` test
  ticket) must be removed in the same merge request / branch that implements
  it: delete the ticket file(s), remove the corresponding index row(s), and
  update any remaining dependency references so no links break. Do not leave
  completed tickets behind in this directory.
- **Workflow:** tickets are executed in dependency order. Pick the lowest-ID
  open ticket whose `Depends on` tickets are all closed (removed from this
  index). For each pair, run the implementation ticket, then its `-T` ticket;
  on test failure loop back to the implementation ticket's production code.
  Closeout creates the branch, commits implementation and tests separately,
  removes the implemented ticket files and index rows, and commits that removal
  on the same branch. The detailed agent procedure, handoff reports and stop
  conditions live in
  [`.agent/skills/ticket-workflow/SKILL.md`](../../.agent/skills/ticket-workflow/SKILL.md).
- **Traceability:** code modules implementing a decision cite governing ADR IDs
  in module docstrings; docs/tickets links connect work to its governing ADRs;
  commit bodies cite the affected ADR IDs. Do not duplicate ADR rationale in
  tickets, standards or code.

## Index

| ID | Title | Type | Depends on |
| --- | --- | --- | --- |
| [T-0001](T-0001-test-harness-and-ci.md) | Test harness, markers, collection guards, factories and CI split | tests | none |
| [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md) | Canonical pixel buffer, G→R→B traversal and shared causal neighborhood | implementation | [T-0001](T-0001-test-harness-and-ci.md) |
| [T-0002-T](T-0002-T-canonical-pixel-buffer-and-causal-neighborhood.md) | Tests for canonical pixel buffer and causal neighborhood | tests | [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md) |
| [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md) | MED/LOCO-I baseline predictor and shared causal feature contract | implementation | [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md) |
| [T-0003-T](T-0003-T-med-loco-i-predictor-and-shared-causal-features.md) | Tests for MED/LOCO-I baseline and shared causal features | tests | [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md) |
| [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md) | Fixed-point primitives, predictor protocol and registry/bundle contract | implementation | [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md) |
| [T-0004-T](T-0004-T-fixed-point-primitives-and-predictor-contract.md) | Tests for fixed-point primitives and predictor contract | tests | [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md) |
| [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md) | Residual mappers and shared causal context model | implementation | [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md), [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md) |
| [T-0005-T](T-0005-T-residual-mappers-and-shared-causal-context-model.md) | Tests for residual mappers and shared causal context model | tests | [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md) |
| [T-0006](T-0006-adaptive-golomb-rice-backend.md) | Adaptive Golomb-Rice backend and pure EntropyBackend protocol | implementation | [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md) |
| [T-0006-T](T-0006-T-adaptive-golomb-rice-backend.md) | Tests for adaptive Golomb-Rice backend and backend protocol | tests | [T-0006](T-0006-adaptive-golomb-rice-backend.md) |
| [T-0007](T-0007-adaptive-range-coder-backend.md) | Adaptive context-conditioned range-coder backend | implementation | [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md), [T-0006](T-0006-adaptive-golomb-rice-backend.md) |
| [T-0007-T](T-0007-T-adaptive-range-coder-backend.md) | Tests for adaptive range-coder backend | tests | [T-0007](T-0007-adaptive-range-coder-backend.md) |
| [T-0008](T-0008-static-context-conditioned-rans-backend.md) | Static context-conditioned rANS backend | implementation | [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md), [T-0006](T-0006-adaptive-golomb-rice-backend.md) |
| [T-0008-T](T-0008-T-static-context-conditioned-rans-backend.md) | Tests for static context-conditioned rANS backend | tests | [T-0008](T-0008-static-context-conditioned-rans-backend.md) |
| [T-0009](T-0009-entropy-facade-and-coder-metadata.md) | Entropy facade composition and coder metadata serialization | implementation | [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md), [T-0006](T-0006-adaptive-golomb-rice-backend.md), [T-0007](T-0007-adaptive-range-coder-backend.md), [T-0008](T-0008-static-context-conditioned-rans-backend.md) |
| [T-0009-T](T-0009-T-entropy-facade-and-coder-metadata.md) | Tests for entropy facade and coder metadata | tests | [T-0009](T-0009-entropy-facade-and-coder-metadata.md) |
| [T-0010](T-0010-model-artifact-bundle-infrastructure.md) | Model artifact bundle infrastructure | implementation | [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md) |
| [T-0010-T](T-0010-T-model-artifact-bundle-infrastructure.md) | Tests for model artifact bundle infrastructure | tests | [T-0010](T-0010-model-artifact-bundle-infrastructure.md) |
| [T-0011](T-0011-linear-ridge-predictor.md) | Context-conditioned linear/ridge predictor | implementation | [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md), [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md) |
| [T-0011-T](T-0011-T-linear-ridge-predictor.md) | Tests for context-conditioned linear/ridge predictor | tests | [T-0011](T-0011-linear-ridge-predictor.md) |
| [T-0012](T-0012-gbdt-predictor.md) | Gradient-boosted tree ensemble predictor | implementation | [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md), [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md) |
| [T-0012-T](T-0012-T-gbdt-predictor.md) | Tests for gradient-boosted tree ensemble predictor | tests | [T-0012](T-0012-gbdt-predictor.md) |
| [T-0013](T-0013-masked-cnn-predictor.md) | Masked CNN predictor | implementation | [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md), [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md) |
| [T-0013-T](T-0013-T-masked-cnn-predictor.md) | Tests for masked CNN predictor | tests | [T-0013](T-0013-masked-cnn-predictor.md) |
| [T-0014](T-0014-training-evaluation-pipeline.md) | Training and evaluation pipeline | implementation | [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md), [T-0011](T-0011-linear-ridge-predictor.md), [T-0012](T-0012-gbdt-predictor.md), [T-0013](T-0013-masked-cnn-predictor.md) |
| [T-0014-T](T-0014-T-training-evaluation-pipeline.md) | Tests for training and evaluation pipeline | tests | [T-0014](T-0014-training-evaluation-pipeline.md) |
| [T-0015](T-0015-container-format-v2.md) | Container format v2 with strict pre-decode validation | implementation | [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md), [T-0009](T-0009-entropy-facade-and-coder-metadata.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md) |
| [T-0015-T](T-0015-T-container-format-v2.md) | Tests for container v2 format and strict validation | tests | [T-0015](T-0015-container-format-v2.md) |
| [T-0016](T-0016-codec-loop-composition-and-image-io.md) | Codec loop, composition root and lossless image I/O | implementation | [T-0002](T-0002-canonical-pixel-buffer-and-causal-neighborhood.md), [T-0003](T-0003-med-loco-i-predictor-and-shared-causal-features.md), [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md), [T-0009](T-0009-entropy-facade-and-coder-metadata.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md), [T-0011](T-0011-linear-ridge-predictor.md), [T-0012](T-0012-gbdt-predictor.md), [T-0013](T-0013-masked-cnn-predictor.md), [T-0015](T-0015-container-format-v2.md) |
| [T-0016-T](T-0016-T-codec-loop-composition-and-image-io.md) | Tests for codec loop, composition root and image I/O | tests | [T-0016](T-0016-codec-loop-composition-and-image-io.md) |
| [T-0017](T-0017-cli-compress-decompress.md) | CLI compress/decompress wiring and error handling | implementation | [T-0016](T-0016-codec-loop-composition-and-image-io.md) |
| [T-0017-T](T-0017-T-cli-compress-decompress.md) | Tests for CLI compress/decompress wiring and error handling | tests | [T-0017](T-0017-cli-compress-decompress.md) |
| [T-0018](T-0018-benchmark-matrix.md) | Benchmark matrix and metrics | implementation | [T-0016](T-0016-codec-loop-composition-and-image-io.md), [T-0017](T-0017-cli-compress-decompress.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md), [T-0005](T-0005-residual-mappers-and-shared-causal-context-model.md) |
| [T-0018-T](T-0018-T-benchmark-matrix.md) | Tests for benchmark matrix and metrics | tests | [T-0018](T-0018-benchmark-matrix.md) |
| [T-0019](T-0019-train-artifacts-and-full-benchmark.md) | Train nine model artifacts and run full Kodak benchmark | implementation | [T-0014](T-0014-training-evaluation-pipeline.md), [T-0018](T-0018-benchmark-matrix.md), [T-0017](T-0017-cli-compress-decompress.md) |
| [T-0019-T](T-0019-T-train-artifacts-and-full-benchmark.md) | Verification tests for trained artifacts and full benchmark | tests | [T-0019](T-0019-train-artifacts-and-full-benchmark.md) |
