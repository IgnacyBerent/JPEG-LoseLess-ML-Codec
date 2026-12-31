# E-ADR-0004 — Adaptive Golomb-Rice baseline entropy backend

- **Category:** Entropy coding

## Context

JPEG-LS/LOCO-I uses context-conditioned adaptive Golomb-Rice coding because it
is extremely simple and close to optimal for geometric (Laplacian-like)
prediction residuals, with optional bias cancellation and run mode for flat
regions. It is a useful reference to validate the custom predictor pipeline and
quantify how much rANS/adaptive range coding improve over the classical
JPEG-LS-style stage.

The external JPEG-LS benchmark already measures the full ISO codec. The custom
adaptive Golomb-Rice backend provides an internal baseline using the same
predictors and shared context model as the other custom entropy coders.

## Decision

Implement **adaptive context-conditioned Golomb-Rice** as the third entropy
backend baseline.

- Use the shared `ContextModel` ids (E-ADR-0003).
- Map signed residuals to nonnegative integers with zigzag mapping:
  `M(e) = 2e` for `e >= 0`, `M(e) = -2e - 1` for `e < 0`.
- Per context maintain running residual magnitude statistics (JPEG-LS-style
  `A`/`N` accumulators) and derive the Golomb-Rice parameter `k` adaptively.
- Optionally implement context bias correction (running bias estimate `B`/`N`
  and correction `C`) before residual mapping, as in LOCO-I/JPEG-LS.
- Encode each mapped integer with Golomb-Rice: unary quotient plus `k` low
  bits (with deterministic parameter clamps and accumulator rescaling).
- Encoder and decoder update all context statistics in identical order.
- Implement as a pure `EntropyBackend`; it does not read pixels. The full
  JPEG-LS run mode/MELCODE alphabet extension is not required initially because
  external JPEG-LS covers the standard; it can be added later if flat-region
  losses matter.

## Consequences

- Adds a simple, fast, integer-only entropy baseline to the benchmark.
- Expected to be slightly worse than rANS/adaptive range coding when paired
  with the same predictor/contexts, illustrating the value of stronger entropy
  coding.
- Raises custom codec combinations to `4 predictors × 3 entropy coders = 12`.
- Provides a direct sanity check that the custom predictor residuals and context
  model behave similarly to JPEG-LS.
- Accumulator rescaling and bias updates must be covered by randomized
  roundtrip tests to prevent encoder/decoder drift.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- ISO/IEC 14495-1 / ITU-T T.87, *JPEG-LS lossless and near-lossless image
  compression*, 1998.
- *Recent Developments in Context-Based Predictive Techniques for Lossless
  Image Compression*, The Computer Journal, 1997.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
