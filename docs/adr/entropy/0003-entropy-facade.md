# E-ADR-0003 — EntropyCoder is a facade composing residual mapper, context model and backend

- **Category:** Entropy coding

## Context

Residual representation and context selection are conceptually part of the
entropy coding stage. Shared context modeling keeps entropy-coder comparisons
fair, while the three entropy backends naturally use different symbol
representations: rANS and adaptive range coding use hybrid token/sign/mantissa
symbols, whereas JPEG-LS-style Golomb-Rice encodes a zigzag-mapped unsigned
residual directly.

Putting image- or pixel-specific logic inside a low-level bit coder would make
backends hard to reuse and test.

## Decision

Treat the injected `EntropyCoder` as a high-level facade composed of three
injected components:

```text
EntropyCoder (facade)
├── ResidualMapper (backend-appropriate representation)
├── ContextModel (shared causal context)
└── EntropyBackend (rANS | adaptive range | adaptive Golomb-Rice)
```

Responsibilities:

- **ResidualMapper**: deterministic invertible mapping between signed integer
  residuals and the backend's symbol representation; no statistical state.
  Supported mappings:
  - `ZigzagMapper` for adaptive Golomb-Rice:
    `M(e) = 2e` for `e >= 0`, `M(e) = -2e - 1` for `e < 0`, giving the
    LOCO-I/JPEG-LS order `0, -1, 1, -2, 2, ...`;
  - `HybridTokenMapper` for rANS/adaptive range: magnitude token
    `0` if `r == 0` else `bit_length(abs(r))`, a sign bit when `r != 0`, and
    `token - 1` mantissa/raw bits.
- **ContextModel**: computes an integer context id from already reconstructed
  causal pixels (quantized local gradients, activity/variance, optionally
  cross-channel differences); same immutable logic runs in encoder and decoder
  for all three backends. Optional causal bias correction (running residual
  mean estimate) is applied before residual mapping and is shared by all
  backends.
- **EntropyBackend**: pure symbol coder over the selected representation:
  - rANS (E-ADR-0001) and adaptive range coding (E-ADR-0002) consume the
    hybrid token stream `(token, context)` plus bypass bits;
  - adaptive Golomb-Rice (E-ADR-0004) consumes zigzag unsigned residuals plus
    context.
  Backends do not read images.
- **Facade**: exposes high-level encode/decode residual operations taking the
  reconstructed image buffer and position, calls context model and mapper,
  drives the injected backend, and serializes coder metadata needed for decode.

Encoder can batch context computation for speed, but context math and residual
representation match decoder streaming calculations exactly.

## Consequences

- All three entropy coders share exact context ids and optional bias correction
  for a fair comparison.
- rANS and adaptive range coding share exact hybrid token representation;
  adaptive Golomb-Rice uses the classical zigzag integer representation.
- Backend implementations stay pure and independently testable.
- Swapping context model or mapper later requires no backend changes.
- The decoder needs a streaming residual API because contexts depend on pixels
  reconstructed by the codec loop.
- Context model must be strictly causal and tested against future-pixel access
  (CORE-ADR-0002).

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
- *LOCO-ANS: An Optimization of JPEG-LS Using an Efficient and Low-Complexity
  Coder Based on ANS*, IEEE Access 2021.
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025.
