# C-ADR-0004 — Deterministic fixed-point ML inference for bit-exact decoding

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

`round_integer` is the shared round-half-away-from-zero right-shift with
`shift` fractional bits (use `shift = 0` for an already-integral prediction).
The exact scalar formulas are:

```text
shift == 0:  round_rshift(x, 0) = x
shift > 0, x >= 0:  round_rshift(x, shift) = (x + (1 << (shift - 1))) >> shift
shift > 0, x < 0:   round_rshift(x, shift) = -(((-x) + (1 << (shift - 1))) >> shift)
```

Thus exact half ties round away from zero. Integer division by a positive
denominator uses the same tie rule:

```text
magnitude = abs(numerator)
rounded = (2 * magnitude + denominator) // (2 * denominator)
round_div(numerator, denominator) = -rounded if numerator < 0 else rounded
```

Fixed-point/saturation rules shared by encoder and decoder:

- `quantize_q(value, fractional_bits, bits=32)` stores
  `saturate(value << fractional_bits, bits)`: an exact left shift with no
  rounding and only saturation as loss, requiring
  `0 <= fractional_bits < bits`.
- `quantize_rational_q(numerator, denominator, fractional_bits, bits=32)`
  computes `round_div(numerator << fractional_bits, denominator)` then
  saturates to signed `bits` bits; `denominator` must be positive.
- `dequantize_q(value, fractional_bits)` is `round_rshift(value, fractional_bits)`.
- `saturate_signed(value, bits)` clamps to
  `[-(1 << (bits - 1)), (1 << (bits - 1)) - 1]` for positive `bits`; scalar
  Python `int` paths are exact with arbitrary precision, while array paths
  require `bits <= 64` and bounds representable in signed `int64`.
- No floating-point arithmetic is permitted in these helpers. Rounding rules
  and tie behavior are shared by encoder and decoder.

Numeric and overflow preconditions:

- NumPy array paths compute in signed `int64` and require input values,
  left-shifts, right-shift offsets and intermediate sums/products to remain
  within signed `int64` (range `[-(1 << 63), (1 << 63) - 1]`). Array
  right-shift/dequantization shifts and array Q-format `fractional_bits` are
  limited to `0..62` (shifts `>= 63` raise `OverflowError`); array Q-format
  and saturation widths must fit `bits <= 64`; clamp/saturation bounds outside
  `int64` raise `OverflowError`.
- Scalar Python `int` paths are exact with arbitrary precision except where an
  explicit width or saturation is requested.
- Scalar `dot_product_int64` computes the exact product/sum with Python
  integers and raises `OverflowError` if the final total leaves signed
  `int64`. Batched `dot_product_int64_batch` accumulates explicitly in
  `int64`; callers must enforce the documented precondition that every product
  and partial sum fits signed `int64`, because it does not perform overflow
  checks.

For selected ML predictors
([P-ADR-0001](../predictors/P0001-selected-ml-predictors.md)), deployment
artifacts must use fixed-point/integer inference or otherwise be proven
bit-identical across encoder and decoder. Model-specific quantization settings
are defined in each predictor ADR; common rules:

- quantized model state is persisted per
  [C-ADR-0006](C0006-ml-libraries-and-model-serialization.md);
- rounding mode and tie behavior are documented and shared by encoder and
  decoder;
- encoder batched inference and decoder sequential/wavefront inference must use
  the same numeric path.

Determinism tests:

- equality between encoder-batched and decoder-sequential predictions on the
  same image;
- equality between predictions before and after model save/load;
- randomized roundtrip through the combined quantized codec.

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
