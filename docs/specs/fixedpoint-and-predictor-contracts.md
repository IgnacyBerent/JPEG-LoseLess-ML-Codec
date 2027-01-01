# Fixed-point and predictor contract specification

Governing ADRs: [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md)
and [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md).
Cross-references:
[C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md),
[causal-traversal.md](causal-traversal.md),
[C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md),
[P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) and
[entropy-coders.md](entropy-coders.md).

## Deterministic integer prediction and rounding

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

## Fixed-point and saturation helpers

Shared by encoder and decoder:

- `quantize_q(value, fractional_bits, bits=32)` stores
  `saturate(value << fractional_bits, bits)`: an exact left shift with no
  rounding and only saturation as loss, requiring
  `0 <= fractional_bits < bits`.
- `quantize_rational_q(numerator, denominator, fractional_bits, bits=32)`
  computes `round_div(numerator << fractional_bits, denominator)` then
  saturates to signed `bits` bits; `denominator` must be positive.
- `dequantize_q(value, fractional_bits)` is
  `round_rshift(value, fractional_bits)`.
- `saturate_signed(value, bits)` clamps to
  `[-(1 << (bits - 1)), (1 << (bits - 1)) - 1]` for positive `bits`; scalar
  Python `int` paths are exact with arbitrary precision, while array paths
  require `bits <= 64` and bounds representable in signed `int64`.
- No floating-point arithmetic is permitted in these helpers. Rounding rules
  and tie behavior are shared by encoder and decoder.

## Numeric and overflow preconditions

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

## Quantized model inference

For selected ML predictors
([P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md)), deployment
artifacts must use fixed-point/integer inference or otherwise be proven
bit-identical across encoder and decoder. Model-specific quantization settings
are defined in each predictor ADR; common rules:

- quantized model state is persisted per
  [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md);
- rounding mode and tie behavior are documented and shared by encoder and
  decoder;
- encoder batched inference and decoder sequential/wavefront inference must use
  the same numeric path.

Determinism tests:

- equality between encoder-batched and decoder-sequential predictions on the
  same image;
- equality between predictions before and after model save/load;
- randomized roundtrip through the combined quantized codec.

## Shared ML predictor target, features and interface

- **Target:** predict the correction to the MED/LOCO-I prediction:
  `target = actual_pixel - MED_prediction`; final prediction is
  `MED_prediction + model_correction`, rounded and clamped per the deterministic
  rule above.
- **Features:** use the shared causal neighborhood and progressive `G → R → B`
  channel layout from
  [causal-traversal.md](causal-traversal.md). Feature families include causal
  spatial neighbors, local gradients/activity/variance, MED value and
  already-decoded previous-channel values. Each predictor ADR chooses its
  model-specific input shape/subset and model architecture, but must not
  redefine causality.

  The shared feature contract version is `v1`; every feature value is an
  integer and feature arrays have dtype `int64`. For a pixel at cursor
  `(channel, row, col)`, the vector order is fixed as follows:
  1. Six spatial neighbors from `STANDARD_OFFSETS`, in order:
     `spatial_left` = `LEFT = (0, -1)`, `spatial_north` = `NORTH = (-1, 0)`,
     `spatial_north_west` = `NORTH_WEST = (-1, -1)`,
     `spatial_north_east` = `NORTH_EAST = (-1, 1)`,
     `spatial_two_north` = `TWO_NORTH = (-2, 0)`, and
     `spatial_two_left` = `TWO_LEFT = (0, -2)`. Out-of-bounds values use the
     shared fixed fallback from [causal-traversal.md](causal-traversal.md).
  2. Three gradients, in order: `gradient_ne = north_east - north`,
     `gradient_nw = north - north_west`, `gradient_w = north_west - left`.
  3. Activity: `activity = abs(gradient_ne) + abs(gradient_nw) + abs(gradient_w)`.
  4. Local variance `local_variance`: integer floor of the population variance
     over the six spatial neighbor values `x_i`, using `N = 6`:
     `local_variance = (N * sum(x_i^2) - (sum(x_i))^2) // (N * N)`
     (integer floor division by 36).
  5. `med_prediction`: the clamped MED/LOCO-I prediction computed from
     `a = left`, `b = north`, `c = north_west`: `min(a, b)` when
     `c >= max(a, b)`, `max(a, b)` when `c <= min(a, b)`, otherwise
     `a + b - c`, then clamped to `[0, (1 << bit_depth) - 1]` per the
     deterministic rule above. It does not use `north_east`.
  6. Already-decoded previous-channel values at the same spatial coordinate in
     `G → R → B` order: no slots for G (channel 0), `prev_g` for R (channel 1),
     and `prev_g` followed by `prev_r` for B (channel 2). Unavailable previous
     channels have no slots and are never fabricated.

  Batch feature extraction has shape
  `(height, width, len(feature_names(channel)))` and dtype `int64`, and equals
  streaming extraction pixel for pixel including boundaries. `feature_names`
  returns the base names in the order above followed by the previous-channel
  slots for that channel.

  The supervised target is exactly `actual_pixel - MED_prediction` where
  `MED_prediction` is the same clamped MED prediction above.
- **Output:** one integer point prediction per subpixel (optional distribution
  heads may be explored only as an extension ADR).
- **Training/evaluation:** follow
  [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)
  in-sample constraints and use per-channel bundles per
  [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md).
- **Interface:** predictor is injected into codec per
  [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md); quantized
  deterministic inference follows the rules above.
