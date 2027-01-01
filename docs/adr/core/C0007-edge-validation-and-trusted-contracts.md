# C-ADR-0007 — Strict schema validation at untrusted edges, trusted contracts inside

- **Category:** Core

## Context

Container headers, coder metadata, CLI arguments and future model-bundle
metadata are untrusted external inputs. Duplicating ad-hoc checks across
layers hides schema rules, lets error behavior drift and tempts putting schema
validation into per-pixel or bitstream hot paths. At the same time, checksum,
framing and numeric invariants cannot be delegated to a general data-validation
library without losing explicit domain guarantees.

## Decision

Validate untrusted data with Pydantic v2 only at schema edges, then pass
trusted immutable contracts inward:

- `jpg_compress.contracts` is a dependency-leaf module holding stable wire-ID
  `StrEnum` types and strict, frozen, extra-forbidding Pydantic models for the
  container header JSON, coder metadata, Golomb-Rice backend metadata, CLI
  requests and the reserved model-bundle metadata shape (artifact loading and
  hash validation remain T-0012's responsibility). Enum-typed wire-ID fields
  use field-level `Field(strict=False)` annotations plus one shared pre-guard
  that rejects non-string/non-enum inputs (such as bytes, numbers and booleans)
  before Pydantic's native lax enum coercion accepts raw wire strings or enum
  members and rejects unknown string IDs.
- Existing module-level stable string constants remain bit-compatible wire
  values; enums are introduced where they improve typed contracts without
  rewriting unrelated interfaces.
- `format/container.py`, `entropy/facade.py` and `entropy/golomb_rice.py`
  validate untrusted bytes or mapped headers through schema models, wrap
  `ValidationError` in domain `ValueError` with context, and convert container
  data into the frozen internal `ContainerHeader` contract. Container reads
  validate the header once; writes validate the constructed header before
  serialization. The CLI validates argparse-derived requests in `cli/main.py`
  and reports failures through `parser.error` (argparse exit), while
  `cli/benchmark.py` validates its request and prints the error to stderr before
  `sys.exit(1)` rather than always raising a domain `ValueError`.
- `utils/pixels.py` defines a frozen, slotted, non-Pydantic `ImageSpec`
  carrying dimensions, bit depth, maximum sample and boundary fallback. The
  public codec boundary validates a canonical buffer once and reuses trusted
  image metadata internally. Internal immutable value objects such as
  `SelectionKey`, `ContainerHeader` and `OwnCodecSpec` are frozen/slotted and
  normalize raw wire strings to the wire-ID enums at construction (the enums
  remain plain `str` values in JSON serialization).
- Pydantic is never used in pixel prediction, context computation, residual
  mapping or entropy bitstream loops.
- These validations remain explicit rather than delegated to schemas: magic and
  framing, header/payload lengths, UTF-8 decoding, container duplicate-JSON-key
  and NaN/Infinity rejection, CRC32, artifact checksums, bitstream
  truncation/overrun, decoded sample range and numeric overflow. Base64
  canonicality is enforced by the Pydantic coder-metadata field validator;
  coder and Golomb-Rice metadata non-finite JSON values are rejected by strict
  schema typing. Golomb-Rice metadata parsing keeps its documented plain
  `json.loads` duplicate-key behavior.

## Consequences

- Schema rules live in one leaf contract module and produce consistent strict
  validation messages at external boundaries.
- Internal layers can rely on validated `ContainerHeader` and `ImageSpec` values
  without re-parsing JSON, while explicit integrity and numeric checks stay
  visible in their owning modules.
- Schema-error wording may differ from earlier hand-written validation errors,
  but container/codec APIs keep `ValueError`/`TypeError` domain exceptions, the
  CLI reports schema failures through argparse or stderr exit status, and
  bitstream and container bytes are unchanged.
- The architecture stays compatible with branch-level hot-path validation cleanup
  without introducing third-party validation into performance-critical loops.

## References

- [C-ADR-0003](C0003-container-format-and-model-artifacts.md)
- [C-ADR-0004](C0004-determinism-and-quantized-inference.md)
- [C-ADR-0006](C0006-ml-libraries-and-model-serialization.md)
- [E-ADR-0004](../entropy/E0004-entropy-facade.md)
- [E-ADR-0005](../entropy/E0005-adaptive-golomb-rice.md)
- Pydantic documentation, strict mode and v2 validation models.
