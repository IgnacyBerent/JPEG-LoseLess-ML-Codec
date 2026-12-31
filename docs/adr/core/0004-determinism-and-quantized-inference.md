# CORE-ADR-0004 — Deterministic fixed-point ML inference for bit-exact decoding

- **Category:** Core

## Context

Lossless reconstruction requires the decoder to reproduce the encoder's
prediction bit-for-bit. Floating-point ML inference can differ between batched
and single-sample calls, BLAS backends or platforms, changing a rounded
prediction by one and corrupting the reconstructed image.

## Decision

Final pixel predictions use a deterministic integer rule:

```text
predicted = clamp(round_integer(prediction), 0, (1 << bit_depth) - 1)
residual = actual - predicted
```

For ML predictors:

- linear/ridge weights and bias are quantized to fixed-point integers after
  training;
- masked CNN weights/activations are quantized to fixed-point/integer
  inference (or otherwise guaranteed bit-identical) after training;
- tree ensembles use deterministic serialization and quantized leaf outputs;
- quantized model state is saved with library-native serializers per
  CORE-ADR-0006;
- encoder batched inference and decoder sequential/wavefront inference must be
  verified to produce identical predictions;
- rounding mode and tie behavior are documented and shared by encoder and
  decoder.

Tests:

- randomized roundtrip tests for every entropy backend and predictor;
- causality tests ensuring no future pixel/channel access;
- equality test between encoder-batch predictions and decoder-sequential
  predictions on the same image;
- container CRC corruption test.

## Consequences

- Predictions are reproducible across runs and platforms on Python integer/NumPy
  operations.
- Quantization slightly changes prediction accuracy compared with float
  inference; measure this as part of model evaluation.
- Quantized model artifacts are also smaller and portable.
- Bitstream roundtrip tests become mandatory for both entropy backends.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm*, IEEE TIP, 2000 (integer reconstruction and residual coding).
- Rhee et al., *A Learned Pixel-by-Pixel Lossless Image Compression Method with
  59K Parameters and Parallel Decoding*, arXiv:2212.01185, 2022 (masked CNN
  probability modeling for lossless coding).
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025
  (integer bitstream state and deterministic entropy coding).
