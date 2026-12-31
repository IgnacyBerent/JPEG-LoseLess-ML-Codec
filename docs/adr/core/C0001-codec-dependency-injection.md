# C-ADR-0001 — Codec composes injected predictor and entropy coder components

- **Category:** Core

## Context

The custom codec must evaluate the selected predictors
([P-ADR-0001](../predictors/P0001-selected-ml-predictors.md)) and selected
entropy coders ([E-ADR-0001](../entropy/E0001-selected-entropy-coders.md)),
including every predictor × entropy combination. Hard-coding the pipeline would
duplicate bitstream and reconstruction logic and make fair ablation impossible.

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
└── EntropyCoder (facade; internals in [E-ADR-0004](../entropy/E0004-entropy-facade.md))
```

Codec-boundary interfaces:

- `Predictor` receives causal reconstructed context and returns an integer
  prediction (or signed residual).
- `EntropyCoder` is the high-level injected facade:
  - `encode_residual(residual, reconstructed_image, position) -> None`
  - `finish() -> bytes`
  - `start_decoder(data, ...) -> None`
  - `decode_residual(reconstructed_image, position) -> int`

Internals of the entropy facade (`ResidualMapper`, `ContextModel`,
`EntropyBackend`) are specified by [E-ADR-0004](../entropy/E0004-entropy-facade.md). The codec owns traversal order,
the reconstructed image buffer and pixel reconstruction; it does not know the
entropy facade internals.

Components are selected by stable IDs stored in the container header. Tests
can inject stub predictors or stub entropy coders; benchmarks compose any
selected predictor with any selected entropy backend.

## Consequences

- Predictor and entropy choices are independently swappable without touching
  the codec loop or container format.
- Encoder can batch computations for speed while the decoder streams residuals
  using contexts derived from reconstructed pixels.
- The composition root becomes the only place that constructs concrete
  implementations; components must not instantiate each other directly or rely
  on global state.
- A per-run composition session caches prepared codec graphs by immutable
  selection key for sequential stream reuse; see
  [C-ADR-0008](C0008-composition-session-and-codec-lifecycle.md).

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
- Mentzer et al., *Practical Full Resolution Learned Lossless Image
  Compression (L3C)*, CVPR 2019.
