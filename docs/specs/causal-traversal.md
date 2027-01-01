# Causal traversal and channel order specification

Governing ADR: [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md).

## Vocabulary and canonical buffers

The image geometry and processing order use these terms throughout the codec
specifications:

- A **row** is a horizontal line of pixels. Rows are numbered from `0` at the
  top to `height - 1` at the bottom; increasing the row index moves **down**.
- A **column** is a vertical line of pixels. Columns are numbered from `0` at
  the left to `width - 1` at the right; increasing the column index moves
  **right**.
- A **pixel** is one spatial location `(row, col)` and contains three **color
  channels**: green (G), red (R) and blue (B).
- A **sample** is the integer value of one channel at one pixel. A sample uses
  `bit_depth` bits; the largest representable sample value is
  `(1 << bit_depth) - 1`.
- A **cursor** `(channel, row, col)` identifies the subpixel currently being
  processed: one channel of one pixel.
- **Raster order** (also called row-major raster order) visits every pixel of
  one channel row by row from top to bottom, and within each row from left to
  right: `(row=0, col=0)`, `(0, 1)`, ..., `(0, width-1)`, then `(1, 0)`, and so
  on.
- **Channel-major traversal** processes all samples of the current channel in
  raster order before starting the next channel. Channels are processed
  progressively in the fixed order **G → R → B**. Thus the full visitation
  order is all of G in raster order, then all of R in raster order, then all of
  B in raster order.

Canonical pixel buffers are `(height, width, 3)` NumPy arrays whose last axis is
G, R, B at indices `0`, `1`, `2`. Color channels in a canonical buffer therefore
use channel index `0` for G, `1` for R and `2` for B. RGB conversion at the I/O
boundary is explicit and lossless: an RGB image stores red, green, blue at
indices `0`, `1`, `2`, so the index order `(1, 0, 2)` maps it to canonical G, R,
B (red moves to index 1, green moves to index 0, blue stays at index 2).

At any point in the traversal, a sample is **already reconstructed** if the
encoder or decoder has already processed and stored it at an earlier cursor in
this channel-major raster order. Encoder and decoder both perform the traversal
in the same order, so they agree on which samples have already been
reconstructed.

## Causality contract

A **strictly causal** read is one that depends only on already reconstructed
samples. At cursor `(channel, row, col)`, only already reconstructed values are
valid inputs:

- In the current channel, the readable samples are all samples in previous rows
  and the samples to the left of `col` in the current row. The current sample
  and all later samples in the row, later rows or same channel are not yet
  reconstructed.
- In previous channels (G for R; G and R for B), the entire channel plane is
  already reconstructed and available at every spatial position, including
  positions that are later in raster order.
- Later channels (for example R while coding G) are not reconstructed and are
  never readable.

### Spatial offsets

A **spatial offset** is written `(dr, dc)`. It is a displacement measured in
pixels relative to the cursor's current channel:

- `dr` is the **row change**: the target row is `row + dr`. Negative `dr`
  moves up/north to an earlier row; positive `dr` moves down/south to a later
  row.
- `dc` is the **column change**: the target column is `col + dc`. Negative `dc`
  moves left/west; positive `dc` moves right/east.

For example, at cursor `(channel, row=2, col=3)`:

| Offset `(dr, dc)` | Meaning | Target `(row, col)` | Causal? |
| ----------------- | ------- | ------------------- | ------- |
| `(0, -1)` (`LEFT`) | one pixel left / west, same row | `(2, 2)` | Yes: already visited in this row |
| `(-1, 0)` (`NORTH`) | one row above / north, same column | `(1, 3)` | Yes: previous row is complete |
| `(-1, -1)` (`NORTH_WEST`) | one row above and one column left | `(1, 2)` | Yes: previous row is complete |
| `(-1, 1)` (`NORTH_EAST`) | one row above and one column right | `(1, 4)` | Yes: previous row is complete |
| `(-2, 0)` (`TWO_NORTH`) | two rows above | `(0, 3)` | Yes: previous row is complete |
| `(0, -2)` (`TWO_LEFT`) | two columns left, same row | `(2, 1)` | Yes: already visited in this row |
| `(0, 0)` | current pixel | `(2, 3)` | No: not yet reconstructed |
| `(0, 1)` | one column right / east, same row | `(2, 4)` | No: future pixel in this row |
| `(1, 0)` | one row below / south, same column | `(3, 3)` | No: future row |
| `(1, -1)` | one row below and one column left | `(3, 2)` | No: future row |

A spatial offset reads the current channel. It is strictly causal exactly when
it points to an already reconstructed sample in that channel. Because raster
order visits earlier rows completely before the current row, this condition is
equivalent to:

```text
dr < 0  or  (dr == 0 and dc < 0)
```

In words: the target is either in an earlier row (`dr < 0`, any `dc`) or in the
same row to the left (`dr == 0` and `dc < 0`). Any other spatial offset is
rejected: `dr > 0` points to a future row even when `dc < 0`, and `dr == 0` with
`dc >= 0` points to the current sample (`dc == 0`) or a future sample in the
same row (`dc > 0`).

The standard spatial offsets, in the shared extraction order used by predictors
and context models, are:

```text
LEFT       = (0, -1)   one pixel left (west) in the same row
NORTH      = (-1, 0)   one row above (north) in the same column
NORTH_WEST = (-1, -1)  one row above and one column left
NORTH_EAST = (-1, 1)   one row above and one column right
TWO_NORTH  = (-2, 0)   two rows above in the same column
TWO_LEFT   = (0, -2)   two columns left in the same row
```

### Channel offsets

A **channel offset** is written `(channel_delta, dr, dc)` and reads a possibly
different channel:

- `channel_delta` is the **channel change** in channel indices: the source
  channel is `channel + channel_delta`. A negative value moves to an earlier
  channel in the progressive G → R → B order (for example `-1` from R reads G,
  and `-1` from B reads R while `-2` from B reads G). Zero means the current
  channel. A positive value would read a later, not-yet-decoded channel and is
  rejected.
- `dr` and `dc` have the same meaning and units (pixels) as in a spatial
  offset; the target pixel is `(row + dr, col + dc)`.

A spatial offset `(dr, dc)` is shorthand for the channel offset
`(0, dr, dc)`. Offset validation is:

- Channel offsets `(channel_delta, dr, dc)` must have `channel_delta <= 0` and
  must resolve to a source channel index `>= 0` (a negative `channel_delta`
  that reaches before G is rejected).
- When `channel_delta < 0`, the source channel is an earlier, completely
  reconstructed channel, so any spatial offset is causal, including `(0, 0)`.
  For example `(-1, 0, 0)` at R reads G at the same pixel, and `(-1, 1, 0)` at B
  reads R one row below the cursor's row because R is already complete.
- When `channel_delta == 0`, the read is in the current channel and must obey
  the spatial causality rule above (target in an earlier row or to the left in
  the same row).
- Positive `channel_delta` (a later channel) is rejected.

The current pixel and future pixels/rows must never be read by a predictor or
context model. Out-of-bounds reads are the only exception to the availability
of earlier-channel samples; they use the fixed fallback below.

## Boundary fallback

Boundary and out-of-bounds samples use the fixed fallback value:

```text
fallback = 1 << (bit_depth - 1)
```

Here `bit_depth` is the number of bits per sample and `<<` is a left bit shift:
`1 << n` equals `2**n`, so the fallback is `2**(bit_depth - 1)`, the midpoint of
the unsigned `bit_depth`-bit sample range. For 8-bit samples the range is
`0..255` and the fallback is `1 << 7 = 128`.

Out-of-bounds spatial coordinates are not clamped to the nearest edge; they
return this fixed fallback instead. The same fallback applies to any spatial
coordinate outside the image bounds and to out-of-bounds reads from an earlier
channel. An in-bounds previous-channel coordinate always returns that channel's
stored sample, even if that coordinate is later than the cursor in raster
order, because the whole previous channel is already reconstructed.

The fallback is defined in terms of the declared `bit_depth`, but the current
implementation contract accepts only 8-bit samples (`bit_depth = 8`), so 8-bit
is the currently accepted contract while the formula remains expressed in terms
of the declared bit depth.

## Shared extraction and parallel traversal

- Encoder and decoder share the same causal-neighborhood extraction helper.
  Canonical buffers and bit depths validate at real boundaries; internal
  extraction helpers trust those validated inputs while preserving fallback and
  causal order.
- One shared causal-neighborhood extraction utility is used across predictors
  and context models; tests must fail if any feature accesses future pixels or
  channels.
- Wavefront or block-parallel decoding may be added later as an optimization
  only if it preserves identical raster-causal semantics.
