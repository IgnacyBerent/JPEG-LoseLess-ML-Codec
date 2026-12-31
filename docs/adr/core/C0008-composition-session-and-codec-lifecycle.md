# C-ADR-0008 — Per-run composition sessions own sequentially reusable prepared codecs

- **Category:** Core

## Context

Each CLI command, file workflow and benchmark image needs the same component
resolution, protocol/bit-depth/compatibility verification and, for ML
predictors, model loading. Rebuilding the configured object graph for every
image repeats that work and makes it hard to tell setup time from codec time.
A module-level cache or sharing one live codec across concurrent streams would
introduce hidden global state and state-leakage risk. The custom benchmark
adapter also previously reached back into the CLI composition layer to perform
file workflows, inverting the package dependency direction.

## Decision

- **Immutable selection key.** A frozen `SelectionKey` identifies a codec
  selection by stable predictor, context-model and entropy IDs, bit depth,
  explicit model reference, models root and validated header model reference
  fields. The composition root centralizes known/wired ID resolution, rejects
  explicit model/model-reference arguments for model-free predictors at the
  CLI/API selection edge, and uses lazy predictor factory resolution plus
  deferred builder imports. Only the CLI package entrypoint and
  `cli.benchmark`/pandas stay lazy; importing `cli.composition` may still load
  entropy/codecs package modules for interfaces and stable wire-ID constants.
- **Per-run composition session.** A `CompositionSession` is created and owned
  by one CLI command/file workflow or one benchmark run; there is no
  module-level mutable or global cache. `prepare` verifies stable IDs,
  component protocols, bit depth and entropy compatibility once and caches the
  prepared `Codec` by `SelectionKey`. `prepare_for_header` derives the key from
  an already validated container header. Model-reference/root fields are part of
  the key so T-0012 model-bundle loading and caching can plug into the same
  session seam without duplicating artifact loading here.
- **Sequential prepared-codec reuse.** A prepared `Codec` graph is built once
  and reused sequentially across streams (images/files). Every `encode`/`decode`
  call enters a fresh stream that explicitly resets per-stream entropy/context
  state through the existing stream entry points. Concurrent or reentrant use
  of the same prepared codec is rejected by a non-blocking stream guard;
  predictors remain stateless and live stream state is never shared.
- **Single validation ownership.** Image validation stays at the codec
  boundary, and container/header/model-reference validation stays in the format
  layer; composition does not duplicate header checks, while explicit CLI/API
  selection model arguments for model-free predictors are rejected at the
  selection edge before codec work or I/O. Entropy coder metadata is still
  validated from untrusted bytes at every decoder stream start, even on a
  reused codec.
- **Layer direction and lazy CLI package.** File workflows (`compress_file`,
  `decompress_file`) live in the CLI/application layer. `codecs/own.py` is a
  thin benchmark adapter that receives a prepared codec and a container-output
  writer and never imports `cli`. The CLI package resolves its `main` entrypoint
  lazily so importing `cli.composition` does not eagerly load
  `cli.benchmark`/pandas; it does not defer all entropy/codecs package imports.
- **Benchmark protocol.** A benchmark run owns one session, prepares all custom
  codec configurations/models before iterating images, and reuses prepared
  codecs across all images and configurations sequentially. Timed scope excludes
  all setup/preparation/verification/model loading, input image conversion/read
  and container writing; custom codec timing covers the codec encode call only.
  Reported sizes are the complete written container sizes. Parallel or
  reentrant use is not permitted.

## Consequences

- Repeated file/image/benchmark streams avoid repeated graph construction and
  future model loading while remaining explicit about lifetime ownership.
- Tests can inject stub predictors/entropy through `Codec`, and can verify that
  preparation happens before timed encoding and that a reused codec produces
  identical streams with no leakage.
- Container/header and entropy metadata validation retain a single owner at
  their untrusted edges; removing duplicate composition checks means invalid
  model references fail in format validation rather than earlier in wiring.
- T-0012 only needs to implement bundle resolution/loading behind the session's
  model-reference key seam; benchmark/T-0012 artifacts are not implemented by
  this decision.

## References

- [C-ADR-0001](C0001-codec-dependency-injection.md)
- [C-ADR-0003](C0003-container-format-and-model-artifacts.md)
- [C-ADR-0006](C0006-ml-libraries-and-model-serialization.md)
- [C-ADR-0007](C0007-edge-validation-and-trusted-contracts.md)
- [E-ADR-0004](../entropy/E0004-entropy-facade.md)
