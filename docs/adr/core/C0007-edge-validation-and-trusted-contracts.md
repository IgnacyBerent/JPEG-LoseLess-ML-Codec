# C-ADR-0007 — Strict schema validation at untrusted edges, trusted contracts inside

- **Category:** Core

## Context

Container headers, coder metadata, CLI requests and model-bundle metadata are
untrusted inputs. Duplicated ad-hoc checks hide schema rules, let errors drift
and tempt validation into hot paths, while checksums, framing and numeric
invariants still need explicit domain guarantees.

## Decision

Use Pydantic v2 strict, frozen, extra-forbidding schemas only at untrusted
edges, then pass trusted immutable contracts inward:

- **Wire schemas.** Edge models cover container headers, coder metadata,
  per-backend metadata, CLI requests and reserved model-bundle metadata.
  Wire-ID fields are native string enums on strict frozen models: JSON edges
  validate untrusted bytes with strict JSON parsing so wire strings are
  accepted natively while non-string and unknown values raise native enum
  errors; Python CLI edges supply enum members produced by argparse. Existing
  stable string constants remain bit-compatible and JSON output keeps plain
  strings. Internal immutable value objects hold typed enum fields and trusted
  data without validation or normalization; boundary and factory paths perform
  wire-string-to-enum conversion and path normalization once on entry.
- **Single canonical protocols.** Codec and entropy internals accept the single
  canonical `Predictor`, `EntropyCoder`, `ResidualMapper`, `ContextModel` and
  `EntropyBackend` protocols with trusted hot-path semantics. Real boundaries
  validate images, requests, container headers and coder metadata once;
  internal component methods trust validated buffers, cursors, ranges and
  stream state. There are no duplicate public/trusted contracts or adapters;
  composition wires concrete components directly, and structural offset/shape
  helpers are trusted inside boundaries.
- **Single ownership.** Container headers validate once on read or before write;
  images validate once at the codec boundary into reusable trusted metadata;
  domain modules translate schema failures to domain exceptions and the CLI
  rejects invalid requests before dispatch. Benchmark requests are validated
  with other CLI requests before `run_benchmark`, which only performs the
  remaining directory/dependency checks (missing PNGs, limit exceeding file
  count, external dependency check) before preparing codecs and iterating.
  Composition does not repeat header checks; entropy metadata is validated from
  untrusted bytes at every decoder stream start.
- **Explicit checks stay explicit.** Pydantic never runs in prediction, context,
  mapper or bitstream loops. Magic/framing, lengths, UTF-8, duplicate JSON keys,
  non-finite constants, CRC32, artifact checksums, bitstream truncation/overrun,
  sample range and numeric overflow remain explicit in their owning modules;
  coder-metadata base64 canonicality is schema-validated, and backend metadata
  parsing follows its specification.

## Consequences

- Edge schemas live in one leaf contract module and reject invalid external
  data consistently.
- Internal layers trust validated headers and image metadata without re-parsing
  JSON, while explicit integrity and numeric checks stay visible locally.
- Error wording may change, but APIs keep domain exceptions, CLI failures stay
  user-facing request errors, and container/bitstream bytes are unchanged.
- Single canonical protocols avoid repeated per-pixel validation and duplicate
  public/trusted method paths without third-party validation in
  performance-critical loops.

## References

- [C-ADR-0003](C0003-container-format-and-model-artifacts.md)
- [C-ADR-0004](C0004-determinism-and-quantized-inference.md)
- [C-ADR-0006](C0006-ml-libraries-and-model-serialization.md)
- [E-ADR-0004](../entropy/E0004-entropy-facade.md)
- [E-ADR-0005](../entropy/E0005-adaptive-golomb-rice.md)
- Pydantic documentation, strict mode and v2 validation models.
