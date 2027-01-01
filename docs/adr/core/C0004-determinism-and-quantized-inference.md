# C-ADR-0004 — Deterministic fixed-point ML inference for bit-exact decoding

- **Category:** Core

## Context

Lossless reconstruction requires the decoder to reproduce the encoder's
prediction bit-for-bit. Floating-point ML inference can differ between batched
and single-sample calls, BLAS backends or platforms, changing a rounded
prediction by one and corrupting the reconstructed image.

## Decision

Final pixel predictions use a deterministic integer rule:
`predicted = clamp(round_integer(prediction), 0, (1 << bit_depth) - 1)` and
`residual = actual - predicted`. Rounding uses the shared
round-half-away-from-zero tie rule (`shift = 0` for already-integral
predictions).

Deployed inference uses deterministic integer/fixed-point helpers without
floating-point arithmetic. The exact scalar rounding formulas, rational
division tie rule, Q-format quantization/dequantization and saturation
contracts, and numeric/overflow preconditions are normative in
[fixedpoint-and-predictor-contracts.md](../../specs/fixedpoint-and-predictor-contracts.md).

For selected ML predictors
([P-ADR-0001](../predictors/P0001-selected-ml-predictors.md)), deployment
artifacts must use fixed-point/integer inference or otherwise be proven
bit-identical across encoder and decoder. Model-specific quantization settings
are defined in each predictor ADR; common rules:

- quantized model state is persisted per
  [C-ADR-0006](C0006-ml-libraries-and-model-serialization.md);
- rounding mode and tie behavior are documented and shared by encoder and
  decoder;
- encoder batched inference and decoder sequential/wavefront inference use the
  same numeric path.

Determinism is verified for encoder-batched versus decoder-sequential
predictions, predictions before and after model save/load, and randomized
roundtrips through the combined quantized codec, as specified in
[fixedpoint-and-predictor-contracts.md](../../specs/fixedpoint-and-predictor-contracts.md).

## Consequences

- Predictions are reproducible across runs and platforms on integer/NumPy
  operations.
- Quantization slightly changes prediction accuracy compared with float
  inference; measure this as part of model evaluation.
- Quantized model artifacts are also smaller and portable.
- Batched NumPy predictor paths must keep all operands and intermediate
  products/sums inside signed `int64`; the shared helpers do not catch
  overflow in every batched operation.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm*, IEEE TIP, 2000 (integer reconstruction and residual coding).
- Rhee et al., *A Learned Pixel-by-Pixel Lossless Image Compression Method with
  59K Parameters and Parallel Decoding*, arXiv:2212.01185, 2022.
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025
  (integer bitstream state and deterministic entropy coding).
