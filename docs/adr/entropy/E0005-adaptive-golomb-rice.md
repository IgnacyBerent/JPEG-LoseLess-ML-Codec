# E-ADR-0005 — Adaptive Golomb-Rice baseline entropy backend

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
backend baseline, with stable wire IDs `backend_id = "golomb_rice"` and
`mapper_id = "zigzag"`.

- Use the shared `ContextModel` ids, optional bias correction, and
  `ZigzagMapper` representation from [E-ADR-0004](E0004-entropy-facade.md).
- Per context maintain running residual magnitude statistics (JPEG-LS-style
  `A`/`N` accumulators) and derive the Golomb-Rice parameter `k` adaptively.
- Encode each mapped integer with Golomb-Rice: unary quotient plus `k` low
  bits, with deterministic parameter clamps and accumulator rescaling.
- Encoder and decoder update all context statistics in identical order.
- Implement as a pure `EntropyBackend`; it does not read pixels. The full
  JPEG-LS run mode/MELCODE alphabet extension is not required initially because
  external JPEG-LS covers the standard; it can be added later if flat-region
  losses matter. There is no bypass stream: `encode_bypass` and
  `decode_bypass` are unsupported and reject calls.

The exact accumulator initialization, `k` derivation and clamp, unary/remainder
bit order, bitstream packing and zero padding, update/rescale order, and
backend metadata JSON schema/validation are normative in
[entropy-coders.md](../../specs/entropy-coders.md).

## Consequences

- Adds a simple, fast, integer-only entropy baseline to the benchmark.
- Expected to be slightly worse than rANS/adaptive range coding when paired
  with the same predictor/contexts, illustrating the value of stronger entropy
  coding.
- Provides a direct sanity check that the custom predictor residuals and context
  model behave similarly to JPEG-LS.
- Accumulator rescaling must be covered by randomized roundtrip tests to prevent
  encoder/decoder drift.
- The exact `A`/`N` initialization, `k` clamp, unary/remainder bit order,
  zero-padded final byte and update/rescale order are part of the bitstream
  contract; a decoder must reproduce them exactly per
  [entropy-coders.md](../../specs/entropy-coders.md).

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- ISO/IEC 14495-1 / ITU-T T.87, *JPEG-LS lossless and near-lossless image
  compression*, 1998.
- *Recent Developments in Context-Based Predictive Techniques for Lossless
  Image Compression*, The Computer Journal, 1997.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
