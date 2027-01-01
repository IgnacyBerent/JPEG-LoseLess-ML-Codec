# E-ADR-0004 — EntropyCoder is a facade composing residual mapper, context model and backend

- **Category:** Entropy coding

## Context

Residual representation and context selection are conceptually part of the
entropy coding stage. Shared context modeling keeps entropy-coder comparisons
fair, while the selected entropy backends
([E-ADR-0001](E0001-selected-entropy-coders.md)) may use different symbol
representations (zigzag unsigned integers versus hybrid token/sign/mantissa
symbols). Putting image- or pixel-specific logic inside a low-level bit coder
would make backends hard to reuse and test.

## Decision

Treat the injected `EntropyCoder` as a high-level facade composed of three
injected components:

```text
EntropyCoder (facade)
├── ResidualMapper (backend-appropriate representation)
├── ContextModel (shared causal context)
└── EntropyBackend (selected per selection ADR)
```

Responsibilities:

- **ResidualMapper**: deterministic invertible mapping between signed integer
  residuals and the backend's symbol representation; no statistical state.
  Shared mappers are `ZigzagMapper` and `HybridTokenMapper`.
- **ContextModel**: computes an integer context id from already reconstructed
  causal pixels; the same immutable logic runs in encoder and decoder for all
  selected backends. Optional causal bias correction (running residual mean
  estimate) is applied before residual mapping and is shared by all backends.
- **EntropyBackend**: pure symbol coder over the selected representation; its
  concrete implementation is defined in the backend's individual ADR (selected
  in [E-ADR-0001](E0001-selected-entropy-coders.md)). Backends do not read
  images and do not own context or mapper logic.
- **Facade**: exposes high-level encode/decode residual operations taking the
  reconstructed image buffer and position, calls context model and mapper,
  drives the injected backend, and serializes coder metadata needed for decode.

The default context model has stable wire ID `shared_causal` and produces 27
context IDs from the four strictly causal neighbors through the shared
causal-neighborhood helper
([C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md)); optional
bias correction is disabled by default and resets between images. The encoder
may batch context computation, but context math and residual representation
match decoder streaming calculations exactly.

The exact mapper formulas and decoder validation, `shared_causal` gradient
quantization and context index, bias-correction estimate/update/rescale rules,
coder metadata JSON schema/canonical encoding/validation and backend-mapper
compatibility are normative in
[entropy-coders.md](../../specs/entropy-coders.md).

## Consequences

- All selected entropy coders share exact context ids and optional bias
  correction for a fair comparison.
- Backends that share a mapper share its exact symbol representation; backend-
  specific mapping choice is documented in its individual ADR.
- Backend implementations stay pure and independently testable.
- Swapping context model or mapper later requires no backend changes.
- The decoder needs a streaming residual API because contexts depend on pixels
  reconstructed by the codec loop.
- Context model must be strictly causal and tested against future-pixel access
  ([C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md)).
- Coder metadata is part of the bitstream contract: changing its schema,
  canonical JSON/base64 encoding, context formula or bias update order requires
  matching encoder/decoder changes.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
- *LOCO-ANS: An Optimization of JPEG-LS Using an Efficient and Low-Complexity
  Coder Based on ANS*, IEEE Access 2021.
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025.
