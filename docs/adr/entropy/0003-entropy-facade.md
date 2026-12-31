# E-ADR-0003 — EntropyCoder is a facade composing residual mapper, context model and backend

- **Category:** Entropy coding

## Context

Residual representation and context selection are conceptually part of the
entropy coding stage, but rANS and range coding must share them for a fair
comparison. Putting image- or pixel-specific logic inside the low-level bit
coder would make backends hard to reuse and test.

## Decision

Treat the injected `EntropyCoder` as a high-level facade composed of three
injected components:

```text
EntropyCoder (facade)
├── ResidualMapper
├── ContextModel
└── EntropyBackend (rANS or adaptive range)
```

Responsibilities:

- **ResidualMapper**: deterministic invertible mapping between signed integer
  residuals and `(token, sign, mantissa bits)`; owns zigzag/magnitude-class
  encoding; no statistical state.
- **ContextModel**: computes an integer context id from already reconstructed
  causal pixels (quantized local gradients, activity/variance, optionally
  cross-channel differences); same immutable logic runs in encoder and decoder.
  Context count is bounded to control rANS table overhead; optional causal bias
  correction can live here.
- **EntropyBackend**: pure symbol coder over `(token, context)` using either
  rANS (E-ADR-0001) or adaptive range coding (E-ADR-0002). It receives tokens
  and contexts and produces/consumes bitstream plus bypass bits; it does not
  read images.
- **Facade**: exposes high-level encode/decode residual operations taking the
  reconstructed image buffer and position, calls context model and mapper,
  drives the injected backend, and serializes coder metadata needed for decode.

Encoder can batch context computation for speed, but context math and residual
representation are identical to decoder streaming calculations.

## Consequences

- Both entropy backends share exact residual binarization and context ids.
- Backend implementations stay pure and independently testable.
- Swapping context model or mapper later requires no backend changes.
- The decoder needs a streaming residual API because contexts depend on pixels
  reconstructed by the codec loop.
- Context model must be strictly causal and tested against future-pixel access.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
- *LOCO-ANS: An Optimization of JPEG-LS Using an Efficient and Low-Complexity
  Coder Based on ANS*, IEEE Access 2021.
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025.
