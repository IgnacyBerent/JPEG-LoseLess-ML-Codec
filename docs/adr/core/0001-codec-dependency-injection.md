# CORE-ADR-0001 — Codec composes injected predictor and entropy coder components

- **Category:** Core

## Context

The custom codec must evaluate several prediction methods and two entropy
coders, including every predictor × entropy combination. Hard-coding the
pipeline would duplicate bitstream and reconstruction logic and make fair
ablation impossible.

Predictive lossless codecs are built from separable stages: prediction,
residual/context modeling, and entropy coding. LOCO-I/JPEG-LS, CALIC and later
learned codecs all follow this decomposition in different implementations.

## Decision

The high-level codec uses **constructor dependency injection**. The composition
root builds the concrete object graph from CLI options or benchmark
configuration.

```text
Codec
├── Predictor
└── EntropyCoder (facade)
    ├── ResidualMapper
    ├── ContextModel
    └── EntropyBackend
```

Interfaces:

- `Predictor` receives causal reconstructed context and returns an integer
  prediction (or signed residual).
- `EntropyCoder` is the high-level injected facade:
  - `encode_residual(residual, reconstructed_image, position) -> None`
  - `finish() -> bytes`
  - `start_decoder(data, ...) -> None`
  - `decode_residual(reconstructed_image, position) -> int`
- `ResidualMapper` maps signed residuals to the backend-appropriate symbol
  representation and back (E-ADR-0003).
- `ContextModel` maps reconstructed causal pixels to a context id shared by all
  entropy backends.
- `EntropyBackend` is a pure symbol coder (rANS, adaptive range coder or
  adaptive Golomb-Rice).

The codec owns traversal order, the reconstructed image buffer and pixel
reconstruction. The entropy facade owns residual representation, context
assignment and bitstream state.

Components are selected by stable IDs stored in the container header. Tests
can inject stub predictors or stub entropy coders; benchmarks compose any
predictor with any of the three entropy backends.

## Consequences

- Predictor and entropy choices are independently swappable without touching
  the codec loop or container format.
- Encoder can batch computations for speed while the decoder uses streaming
  symbol decoding with contexts derived from reconstructed pixels.
- Contexts are shared by all entropy backends and rANS/adaptive range share
  hybrid residual mapping, so compression differences isolate the backend
  algorithm; adaptive Golomb-Rice uses its classical zigzag representation.
- The composition root becomes the only place that constructs concrete
  implementations; components must not instantiate each other directly or rely
  on global state.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
- Mentzer et al., *Practical Full Resolution Learned Lossless Image
  Compression (L3C)*, CVPR 2019.
