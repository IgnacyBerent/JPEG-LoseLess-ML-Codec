# Coding standards

The normative conventions for the lossless image codec. Architectural decisions
and their context/rationale live in the
[architecture decision records](../adr/README.md); exact wire formats, JSON
schemas, formulas and algorithm contracts live in
[specifications](../specs/README.md); this document is the day-to-day rules
that keep those decisions true.

Rules name concepts and contracts, not specific files or symbols. When a rule
and the code disagree, the rule wins — change one of them deliberately. Modules
implementing an ADR decision cite the governing ADR ID in their module docstring;
standards, tickets and other Markdown use relative links with the ADR ID as link
text and never duplicate ADR rationale or spec details.

## Enforcement

A standard must be enforceable, or it is only a suggestion. The project runs:

| Tool / rule                    | Rule source                         | Protects                                                                                                     |
| ------------------------------ | ----------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `ruff format --check .`        | `ruff.toml` `[format]`              | 100-column formatting, double quotes, space indentation, formatted docstring code.                           |
| `ruff check .`                 | `ruff.toml` `[lint]`                | Import order and absolute imports, naming, print bans outside entry points, complexity ≤ 15, args ≤ 7, bug/error rules. |
| `mypy src tests`               | `pyproject.toml` `[tool.mypy]`      | Strict typing in `src`; configured typing rules for tests.                                                   |
| pytest unit/static/integration | `pyproject.toml` pytest config      | Behavioural contracts, AST/inventory boundary scans, strict markers, random order and tier collection guards. |
| CI workflow                    | `.github/workflows/ci.yml`          | Required format, lint, mypy and default test checks on push/pull request; integration stays optional/manual.  |

Add a rule to this table only when a tool or test can fail it. Conventions that
cannot be enforced belong in review, not here.

## 1. Naming

- **Files and directories:** `snake_case`. One concept per file; the filename
  names that concept.
- **Modules:** no abbreviations except well-established ones (`cli`, `utils`,
  `crc32`, `rans`, `gbdt`, `cnn`). Interfaces live in `base.py`; package
  facades in `__init__.py`.
- **Classes:** `PascalCase`. Protocols and interfaces name the capability
  (`Predictor`, `EntropyCoder`, `EntropyBackend`); exceptions end in `Error`;
  enums end in `Type`, `Mode`, or `Kind`.
- **Functions:** `snake_case`, verb-first (`encode_image`, `decode_residual`,
  `validate_header`, `extract_causal_context`). Private helpers take a leading
  underscore; the underscore marks module-private intent, not an access ban —
  tests may import these symbols to exercise a pure branch directly.
- **Constants:** `SCREAMING_SNAKE_CASE`, module-level, declared `Final` when
  they are protocol, component-ID, magic-number or identity values that must
  stay identical between encoder and decoder.
- **Stable component IDs:** predictor, context-model and entropy-backend IDs are
  snake_case wire values (`loco_i`, `linear`, `gbdt`, `masked_cnn`, `rans`,
  `range`, `golomb_rice`). They are protocol values, not display labels: never
  derive them from class names at runtime, and never rename one without a
  container version change or new ADR.

## 2. Package layout and dependency direction

The package decomposes the codec into separately testable stages:

```text
src/jpg_compress/
├── cli/          # argument parsing, file workflows, benchmark orchestration and composition root
├── codecs/       # external adapters, custom benchmark adapter and codec loop
├── predictors/   # predictor interfaces, registry, shared features and implementations
├── entropy/      # facade, mapper, context model and backends
├── format/       # versioned .mjc container and model artifact bundle validation/serialization
├── utils/        # image conversion, causal helpers, fixed-point and process helpers
├── contracts.py  # wire-contract enums and strict edge schemas
└── models.py     # model artifact metadata helpers
```

**Boundary rules:**

1. **Dependency direction is `cli -> codecs -> predictors/entropy/format`.**
   `predictors`, `entropy` and `format` never import `codecs`, `cli`; `predictors`
   and `entropy` are independent of each other;
   `format` contains no predictor, entropy or codec implementation logic. Shared
   causal helpers live in `utils/` below all of them.
2. **Predictors are independent of codecs.** A predictor consumes causal
   reconstructed context and returns an integer prediction or residual; it does
   not own traversal, container handling, image loading or entropy coding.
3. **Entropy backends are pure symbol coders.** A backend consumes and produces
   symbols/bitstream state through the facade contract. It never reads pixel
   buffers, computes contexts or owns residual-mapper logic; those live in the
   injected facade components.
4. **Composition root only.** A dedicated wiring module in the CLI/benchmark
   entry layer is the only place that constructs concrete predictors, entropy
   facades/backends, loaders and container services from configuration. The
   codec loop receives interfaces through its constructor; predictors, entropy
   components, codec loops and format helpers must not instantiate concrete
   collaborators or reach for global state.
5. **No I/O or model loading inside processing paths.** Codec loops,
   predictors, context models, entropy facades/backends and container
   serializers perform no filesystem, process, network or model-loading I/O.
   The model artifact bundle infrastructure in `format/artifacts.py` is the
   explicit validation, serialization and loader boundary for model bundles;
   it is invoked by the composition/loader boundary, and loaded immutable state
   is injected once and reused across the image. Opening images/files otherwise
   happens at the composition/loader boundary.
6. **Validation, model and container boundaries stay explicit.** `format/`
   validates magic, version, dimensions, channel/bit depth, component IDs,
   payload length and CRC32 before decoding; the model loader validates bundle
   metadata, all three per-channel artifacts, content hashes, library/version
   metadata and quantization metadata before loading an artifact. Invalid or
   missing data raises a specific error — never a silent fallback, default or
   swallowed exception. PyTorch artifacts load with
   `torch.load(..., weights_only=True)`.

The layered direction and interface-only dependencies are enforced by a static
AST/inventory scan in the `static` test tier (`tests/static/`). The scan is the
machine-readable version of these rules and documents its own rule set in its
module docstring.

## 3. Causal access and shared traversal

The codec implements the causality contract of
[C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md) with
normative offsets, boundary fallback and buffer layout in
[causal-traversal.md](../specs/causal-traversal.md):

- Traverse pixels in raster order (row by row, left to right) and channels
  progressively **G -> R -> B**.
- At pixel `(row, col, channel)`, read only already reconstructed values:
  prior pixels of the current channel, the entire already-decoded previous
  channels, and raster-safe spatial offsets (left, north, north-west,
  north-east, two-north, two-left). Never read the current pixel, future pixels,
  future rows, or later channels.
- Encoder and decoder share the traversal and channel-order contract; do not
  fork order or boundary handling between them.
- Use the single shared causal-neighborhood extraction utility across
  predictors and context models. Boundary pixels use deterministic shared
  handling (replicate nearest valid neighbor or a documented fixed fallback),
  and tiny `1x1`, `2x2` and edge images are covered by tests.
- Any batched or wavefront optimisation must preserve identical raster-causal
  semantics and bitstreams. Tests must fail if any feature reads a future pixel
  or channel.

## 4. Deterministic integer and fixed-point inference

Deployed inference implements
[C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) with
normative rounding, saturation and overflow rules in
[fixedpoint-and-predictor-contracts.md](../specs/fixedpoint-and-predictor-contracts.md):

- Predictions use the deterministic integer rule
  `clamp(round_integer(prediction), 0, (1 << bit_depth) - 1)` with a shared,
  documented rounding/tie rule; residuals are `actual - predicted`.
- **No floating point or ML-framework calls in deployed inference loops.**
  Predictors persist quantized fixed-point/integer parameters and run through
  deterministic integer/NumPy integer operations. Do not call scikit-learn
  `predict`, PyTorch module forward passes, `float`, or floating-point matrix
  ops inside encode/decode prediction loops.
- Accumulate fixed-point dot products in a documented wider integer type
  (for example `int64`) and apply predictor-specific quantization settings from
  the governing predictor ADR. Encoder batched path and decoder
  sequential/wavefront path use exactly the same numeric path.
- Predictions must be bit-identical before and after save/load and between
  encoder and decoder; cover this in the determinism and integration tests.

## 5. Stable IDs, bit-exact serialization and overhead accounting

Container and artifact rules implement
[C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md),
[C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) and
[P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), with the
normative byte/JSON layout in
[container-format.md](../specs/container-format.md) and coder metadata schema in
[entropy-coders.md](../specs/entropy-coders.md):

- Store stable component IDs plus model artifact ID/version/content hash in the
  container header; validate them before decoding and fail clearly on mismatch.
- Serialization is deterministic and bit-exact: identical inputs, component IDs,
  settings and model artifacts produce identical container bytes. Do not rely
  on set/dict iteration order, random seeds, locale, timestamps or
  platform-dependent floating formatting in headers or coder metadata.
- Serialize artifacts with the library-native serializers selected in the ADR
  (`joblib` for scikit-learn predictors, `torch.save` with `weights_only=True`
  loading for PyTorch); raw training checkpoints are never deployment artifacts.
- Compressed size accounting includes the container header, model-reference
  metadata, coder metadata/tables and payload length; model artifact size is
  reported separately. Never measure payload-only sizes for benchmark claims.

## 6. Functions, classes and dependency injection

- **Pure functions for stateless logic.** If a helper never touches instance
  state or I/O, it is a module-level function, not a method. Mappers, context
  computation, causal extraction, header encoding/decoding and format helpers
  are pure functions over explicit inputs.
- **A class is justified only by state or lifecycle:** adaptive coder state,
  codec traversal session, loaded model bundle, configuration/registry objects,
  or a configured external adapter. A class that wraps a single stateless
  function is not justified.
- **One responsibility per function.** Extract named helpers rather than
  commenting a block; the name becomes the documentation.
- **Constructor dependency injection.** The codec receives `Predictor` and
  `EntropyCoder`; the entropy facade receives its `ResidualMapper`,
  `ContextModel` and `EntropyBackend`; per the [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md)
  and [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md) contracts and the
  [entropy-coders specification](../specs/entropy-coders.md).
  Components never construct each other, read globals or import concrete
  siblings. Only the composition root builds the object graph.
- **SOLID without ceremony.** Depend on the collaborator you call, not a global.
  Introduce a Protocol/interface only at a real injection boundary or when more
  than one implementation exists or is genuinely planned. No speculative
  abstraction.
- **Injected models are held, not loaded per call.** A predictor that needs a
  trained artifact receives its loaded channel bundle from the loader boundary;
  its per-pixel inference performs no file reads, deserialization or tool calls.

## 7. Size — smell indicators, not limits

There are no hard size caps. When a unit crosses an indicator below, stop and ask
whether it has more than one responsibility. Crossing one is not automatically
wrong, but it needs a reason.

| Smell indicator                | Likely fix                                                         |
| ------------------------------ | ------------------------------------------------------------------ |
| File approaches ~300 lines     | Split by stage/responsibility, not alphabetically.                 |
| Function approaches ~60 lines  | Extract named helpers; the helper name replaces the comment.       |
| More than ~7 parameters        | Introduce a parameter object or header/context type (lint-enforced). |
| Nesting deeper than 3–4 levels | Use early returns and inverted conditions.                         |
| High cyclomatic complexity     | Split branches; complexity limit is lint-enforced at 15.           |
| Logic duplicated in 2+ places  | Extract a shared helper or move it to the owning module.           |

## 8. Intra-file order

### 8.1 Header order

```text
module docstring (required when implementing an ADR; state contract/why)
imports:  standard library -> third-party -> first-party (absolute only)
constants and module-level Final values (including stable IDs)
enums and type aliases
types (Protocols, dataclasses, NamedTuple)
classes
functions (public, then private)
mappings, registries, and exports
```

### 8.2 Step-down rule

Arrange definitions top-to-bottom in reading order of execution: if `A` calls
`B`, `A` appears above `B`. Order is entrypoint -> orchestrator -> single-purpose
helpers -> primitives; public before private; module-level registries that
reference functions last.

## 9. Self-documenting code, comments and docstrings

- **Types, names and atomic helpers document the code.** Prefer a clear name or
  helper over a comment that merely narrates the next line.
- **Comments explain non-obvious local operations and the why:** format
  constraints, causal-safety rationale, numeric tie-breaking/rounding choices,
  protocol quirks, boundary cases, deliberate deviations, and the local meaning
  of otherwise opaque operations such as bit shifts, masks, packed fields and
  accumulator rescaling (for example, that a shift scales by `2**bits` or a
  mask extracts low bits). Keep them local and behavior-stable; do not restate
  whole algorithms or normative formulas from
  [specifications](../specs/README.md). Long adversarial-analysis comments that
  record reasoning the code cannot express are encouraged.
- **Docstrings follow [docstrings.md](docstrings.md).** Cover the public
  contract and non-obvious behaviour, never the signature, filename or step
  numbers. A module implementing an ADR decision cites its governing ADR ID in
  the module docstring; docs, tickets and standards link ADRs and specs
  relatively and do not duplicate their rationale or details.
- **No dead or commented-out code, no debug prints or `breakpoint`.** Print is
  allowed only in the CLI/benchmark entry modules excluded by `ruff.toml`. A
  `TODO` references a tracked ticket.
- **Suppressions carry their code and, when non-obvious, a short reason.**

## 10. New-code checklist

01. `snake_case` filename naming one concept; module in the canonical layout.
02. Imports respect the package direction; no I/O or model loading inside codec
    loops, predictors, entropy backends or format helpers.
03. Causal access uses shared extraction and the raster G -> R -> B contract;
    no current/future pixel reads.
04. Numeric path is deterministic integer/fixed-point; no float or ML framework
    calls in deployed inference loops.
05. Stable component IDs and model references are validated; serialization is
    bit-exact and metadata overhead is accounted for.
06. Raw training checkpoints never shipped as deployment artifacts; loader
    validates metadata, versions and checksums and raises explicit errors.
07. Composition root is the only construction site; collaborators injected via
    interfaces; classes only where state or lifecycle exists.
08. Header order and step-down rule respected; no smell indicator crossed
    without a reason.
09. Comments explain the why and non-obvious local operations; docstrings are
    Google-style contracts; ADR rationale and spec details are linked, not
    duplicated.
10. Formatting, linting, type checks, static scans and unit tests pass; add
    integration coverage where real tools, datasets, models or CLI roundtrips
    are involved.

Architectural decisions and their rationale live in the
[ADR index](../adr/README.md); normative formats, schemas and formulas live in
the [specifications index](../specs/README.md). Follow-up gaps and known debt
are tracked in tickets (use `docs/tickets/` when the project has a ticket tree)
rather than described as permanent exceptions here.
