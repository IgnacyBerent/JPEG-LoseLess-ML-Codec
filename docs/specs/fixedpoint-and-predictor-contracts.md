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

Samples are unsigned integers in `[0, (1 << bit_depth) - 1]`, where `bit_depth`
is the number of bits per sample and `1 << bit_depth` is the power of two
`2**bit_depth` (left-shifting `1` by `bit_depth` bits). For 8-bit samples the
valid sample range is `0..255`. A **residual** is the signed difference
`actual - predicted` in sample-value units.

Final pixel predictions use a deterministic integer rule:

```text
predicted = clamp(round_integer(prediction), 0, (1 << bit_depth) - 1)
residual = actual - predicted
```

Here `prediction` is the predictor's unrounded integer estimate, `clamp` limits
it to the valid sample range `[0, 2**bit_depth - 1]`, and `round_integer` is the
shared round-half-away-from-zero right-shift with `shift` fractional bits (use
`shift = 0` for an already-integral prediction).

A right shift by `shift` bits represents dividing by `2**shift`; rounding
returns the nearest integer, and exact half ties round away from zero (to the
next more positive or more negative integer, never toward zero). A fixed-point
input with `shift` fractional bits stores the real value `x / 2**shift`. The
exact scalar formulas are:

```text
shift == 0:  round_rshift(x, 0) = x
shift > 0, x >= 0:  round_rshift(x, shift) = (x + (1 << (shift - 1))) >> shift
shift > 0, x < 0:   round_rshift(x, shift) = -(((-x) + (1 << (shift - 1))) >> shift)
```

In the formula, `1 << (shift - 1)` is half of `2**shift`; adding that offset
before the floor right shift makes an exact half round up in magnitude. The
negative branch applies the same magnitude rounding and restores the minus
sign, so ties round away from zero on both sides. Here `x` is the integer
fixed-point value and `shift` is a non-negative number of fractional bits. For
example with `shift = 2` (dividing by `4`): `round_rshift(6, 2) = (6 + 2) >> 2 =
2` (`1.5` rounds to `2`), `round_rshift(-6, 2) = -2` (`-1.5` rounds to `-2`),
`round_rshift(2, 2) = 1` (`0.5` rounds to `1`), and
`round_rshift(1, 2) = 0` (`0.25` rounds to `0`).

Integer division by a positive denominator uses the same tie rule:

```text
magnitude = abs(numerator)
rounded = (2 * magnitude + denominator) // (2 * denominator)
round_div(numerator, denominator) = -rounded if numerator < 0 else rounded
```

Here `numerator` and `denominator` are integers, `denominator > 0`, `abs`
takes the non-negative magnitude, and `//` is floor division. Dividing
`2 * magnitude + denominator` by `2 * denominator` is equivalent to dividing
the magnitude by `denominator` with exact half ties rounded up, after which the
original sign is restored; for example `round_div(5, 2) = 3`,
`round_div(-5, 2) = -3`, `round_div(4, 3) = 1`, `round_div(5, 3) = 2` and
`round_div(-5, 3) = -2`. Thus exact half ties away from zero, and when
`denominator = 1 << shift` the result equals `round_rshift(numerator, shift)`.

## Fixed-point and saturation helpers

A **Q-format** fixed-point value stores a real number scaled by
`2**fractional_bits`: an integer `stored` represents `stored / 2**fractional_bits`.
`fractional_bits` is the number of fractional bits and `bits` is the signed
storage width in bits (default `32`). For example `fractional_bits = 4` means
one unit of the stored integer is `1/16`, so stored value `48` represents
`48 / 16 = 3`. **Saturation** clamps a value to a signed `bits`-bit range
`[-(1 << (bits - 1)), (1 << (bits - 1)) - 1]`, which for `bits = 8` is
`-128..127`.

Shared by encoder and decoder:

- `quantize_q(value, fractional_bits, bits=32)` stores
  `saturate(value << fractional_bits, bits)`: an exact left shift scales
  whole-unit integer `value` by `2**fractional_bits` with no rounding, and
  saturation is the only lossy step. It requires
  `0 <= fractional_bits < bits`. For example `quantize_q(3, 4)` gives
  `3 << 4 = 48`.
- `quantize_rational_q(numerator, denominator, fractional_bits, bits=32)`
  computes `round_div(numerator << fractional_bits, denominator)` then
  saturates to signed `bits` bits; `denominator` must be positive. The left
  shift scales the ratio by `2**fractional_bits` into Q-format before the
  rounded division; for example `quantize_rational_q(1, 3, 4)` computes
  `round_div(16, 3) = 5`, storing `5 / 16 = 0.3125` (the nearest Q4 value to
  `1/3`).
- `dequantize_q(value, fractional_bits)` is
  `round_rshift(value, fractional_bits)`: it converts stored Q-format back to
  whole units by dividing by `2**fractional_bits` with the same half-away
  rounding rule.
- `saturate_signed(value, bits)` clamps to
  `[-(1 << (bits - 1)), (1 << (bits - 1)) - 1]` for positive `bits`; scalar
  Python `int` paths are exact with arbitrary precision, while array paths
  require `bits <= 64` and bounds representable in signed `int64`.
- No floating-point arithmetic is permitted in these helpers. Rounding rules
  and tie behavior are shared by encoder and decoder.

## Numeric and overflow preconditions

- NumPy array paths compute in signed `int64` (a signed 64-bit integer range
  `[-(1 << 63), (1 << 63) - 1]`) and require input values, left-shifts,
  right-shift offsets and intermediate sums/products to remain within signed
  `int64`. Array right-shift/dequantization shifts and array Q-format
  `fractional_bits` are limited to `0..62` (shifts `>= 63` raise
  `OverflowError`, because the intermediate value or rounding offset would not
  fit signed 64 bits); array Q-format and saturation widths must fit
  `bits <= 64`; clamp/saturation bounds outside `int64` raise `OverflowError`.
- Scalar Python `int` paths are exact with arbitrary precision except where an
  explicit width or saturation is requested.
- Scalar `dot_product_int64` computes the exact product/sum with Python
  integers and raises `OverflowError` if the final total leaves signed
  `int64`. A dot product is the sum of componentwise products of two equal-length
  one-dimensional vectors. Batched `dot_product_int64_batch` accumulates
  explicitly in `int64`; callers must enforce the documented precondition that
  every product and partial sum fits signed `int64`, because it does not
  perform overflow checks.

## Quantized model inference

For selected ML (machine-learning) predictors
([P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md)), deployment
artifacts must use fixed-point/integer inference or otherwise be proven
bit-identical across encoder and decoder. Model-specific quantization settings
are defined in each predictor ADR; common rules:

- quantized model state is persisted per
  [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md);
- rounding mode and tie behavior are documented and shared by encoder and
  decoder;
- encoder batched inference and decoder sequential or wavefront (parallel by
  anti-diagonal) inference must use the same numeric path.

Determinism tests:

- equality between encoder-batched and decoder-sequential predictions on the
  same image;
- equality between predictions before and after model save/load;
- randomized roundtrip through the combined quantized codec.

## Shared ML predictor target, features and interface

A **subpixel** is one channel of one pixel, identified by the cursor
`(channel, row, col)` defined in
[causal-traversal.md](causal-traversal.md). The shared feature contract uses
integer features and signed 64-bit (`int64`) feature arrays.

- **Target:** predict the correction to the **MED** (Median Edge Detector) /
  LOCO-I prediction: `target = actual_pixel - MED_prediction`, where
  `actual_pixel` is the true sample value at the cursor; final prediction is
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
  `(channel, row, col)`, the feature vector order is fixed as follows:

  1. Six spatial neighbors from `STANDARD_OFFSETS`, in order (offsets are
     `(dr, dc)` row/column displacements in pixels as defined in
     [causal-traversal.md](causal-traversal.md)): `spatial_left` =
     `LEFT = (0, -1)`, `spatial_north` = `NORTH = (-1, 0)`,
     `spatial_north_west` = `NORTH_WEST = (-1, -1)`,
     `spatial_north_east` = `NORTH_EAST = (-1, 1)`,
     `spatial_two_north` = `TWO_NORTH = (-2, 0)`, and
     `spatial_two_left` = `TWO_LEFT = (0, -2)`. Out-of-bounds values use the
     shared fixed fallback from [causal-traversal.md](causal-traversal.md).
  2. Three gradients, in order: `gradient_ne = north_east - north`,
     `gradient_nw = north - north_west`, `gradient_w = north_west - left`.
     Here `left`, `north`, `north_west` and `north_east` are the sample values
     at the corresponding spatial neighbors, and each gradient is a signed
     sample-value difference.
  3. Activity: `activity = abs(gradient_ne) + abs(gradient_nw) + abs(gradient_w)`,
     the sum of the magnitudes of the three gradients (a non-negative integer).
  4. Local variance `local_variance`: integer floor of the population variance
     over the six spatial neighbor values `x_i` (for `i = 1..6`), using `N = 6`:
     `local_variance = (N * sum(x_i^2) - (sum(x_i))^2) // (N * N)` (integer
     floor division by `36`). Here `x_i^2` is the square of neighbor `i`, and
     the identity `N * sum(x_i^2) - (sum(x_i))^2 = N**2 * population_variance`
     computes the population variance with exact integers and no floating
     point. For example six neighbor values `[0, 0, 0, 0, 0, 6]` have
     `sum = 6` and `sum(x_i^2) = 36`, giving
     `(6 * 36 - 36) // 36 = 180 // 36 = 5`.
  5. `med_prediction`: the clamped MED/LOCO-I prediction computed from
     `a = left`, `b = north`, `c = north_west`: `min(a, b)` when
     `c >= max(a, b)`, `max(a, b)` when `c <= min(a, b)`, otherwise
     `a + b - c`, then clamped to `[0, (1 << bit_depth) - 1]` per the
     deterministic rule above. It does not use `north_east`. In words, when the
     upper-left value `c` lies beyond the range of `a` and `b`, the prediction
     is the nearer of `a` and `b`; when `c` lies between them, it extrapolates
     the plane as `a + b - c`. For example `a = 10`, `b = 20`, `c = 15` gives
     `10 + 20 - 15 = 15`.
  6. Already-decoded previous-channel values at the same spatial coordinate in
     `G → R → B` order: no slots for G (channel 0), `prev_g` for R (channel 1),
     and `prev_g` followed by `prev_r` for B (channel 2). Unavailable previous
     channels have no slots and are never fabricated. (For example, coding R
     can read the complete reconstructed G plane at the same pixel, while
     coding G has no earlier channel to read.)

  Batch feature extraction has shape
  `(height, width, len(feature_names(channel)))` and dtype `int64`: axes are
  row, column and feature index. It equals streaming extraction pixel for pixel
  including boundaries. `feature_names(channel)` returns the base names in the
  order above followed by the previous-channel slots for that channel.

  The supervised target is exactly `actual_pixel - MED_prediction` where
  `MED_prediction` is the same clamped MED prediction above.
- **Output:** one integer point prediction per subpixel (optional distribution
  heads may be explored only as an extension ADR).
- **Training/evaluation:** follow
  [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)
  in-sample constraints and use per-channel bundles per
  [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md).
- **Interface:** predictor is injected into codec per
  [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) using the single
  canonical `Predictor` protocol with trusted hot-path semantics after boundary
  validation; quantized deterministic inference follows the rules above.
