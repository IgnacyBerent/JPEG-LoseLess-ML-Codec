# C-ADR-0008 — Per-run composition sessions own sequentially reusable prepared codecs

- **Category:** Core

## Context

Each CLI command, file workflow and benchmark image repeats component
resolution, protocol/bit-depth/compatibility verification and ML model loading.
Rebuilding the graph per image blurs setup versus codec time, while a global
cache or shared live codec risks hidden state and leakage. The benchmark adapter
also previously reached back into CLI composition for file workflows.

## Decision

- **Immutable selection key.** A frozen key identifies a selection by stable
  IDs (typed wire enums normalized at the selection boundary or factory), bit
  depth, explicit model reference, models root and validated header
  model-reference fields. The composition root resolves known/wired IDs and
  rejects model arguments for model-free predictors at the CLI/API selection
  edge.
- **Per-run session.** One composition session is owned by each CLI command,
  file workflow or benchmark run; no module-level mutable/global cache exists.
  Preparation verifies stable IDs, bit depth and entropy compatibility once,
  then caches the codec by key; header preparation derives the key from a
  validated header. Model-reference/root fields belong to the key so bundle
  loading/caching can plug in without duplicate loading.
- **Sequential reuse.** A prepared codec graph is built once and reused
  sequentially across streams. Each encode/decode enters a fresh stream that
  resets entropy/context state via stream entry points; a non-blocking guard
  rejects concurrent or reentrant use, and predictors stay stateless. Prepared
  collaborators implement the single canonical protocols with trusted hot-path
  semantics and are wired directly by composition without adapters.
- **Single validation ownership.** Images validate at the codec boundary;
  containers/headers/model references validate in the format layer; composition
  does not duplicate header checks and rejects selection model arguments for
  model-free predictors before codec work or I/O. Entropy metadata is still
  validated from untrusted bytes at every decoder stream start, even on reused
  codecs.
- **Layer direction and benchmark protocol.** File workflows stay in the
  CLI/application layer; the benchmark adapter receives a prepared codec and
  container writer and never imports the CLI. A benchmark run owns one session,
  prepares all custom codecs before iterating images and reuses them
  sequentially. Timed scope excludes setup, verification, model loading, image
  read/conversion and container writing; custom timing covers only codec encode.
  Sizes are complete containers, and parallel/reentrant use is forbidden.

## Consequences

- Repeated streams avoid repeated graph construction and model loading while
  lifetime ownership stays explicit.
- Tests can inject stub collaborators and verify preparation-before-timing and
  identical, leak-free streams on reused codecs.
- Container/header and entropy metadata keep single validation owners; invalid
  model references fail in format validation rather than earlier wiring.

## References

- [C-ADR-0001](C0001-codec-dependency-injection.md)
- [C-ADR-0003](C0003-container-format-and-model-artifacts.md)
- [C-ADR-0006](C0006-ml-libraries-and-model-serialization.md)
- [C-ADR-0007](C0007-edge-validation-and-trusted-contracts.md)
- [E-ADR-0004](../entropy/E0004-entropy-facade.md)
