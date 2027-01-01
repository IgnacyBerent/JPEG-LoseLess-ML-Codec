# Entropy coder specification

Governing ADRs: [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md) and
[E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md). Cross-references:
[C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md),
[C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md),
[C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and
[causal-traversal.md](causal-traversal.md).

## Notation and integer operations

Entropy coding operates on integer values and bits. The following notation is
used throughout this specification:

- A **residual** (written `r` or `e` below) is a signed integer in sample-value
  units: the difference `actual - predicted` between the true sample and its
  prediction. For 8-bit samples a raw residual lies in `[-255, 255]`, and
  bias-adjusted residuals can be larger.
- A **mapped symbol** is an integer representation produced by a residual
  mapper for a backend. It is non-negative in the shared mappings.
- A **context** (or **context ID**, written `ctx`) is an integer index that
  selects one adaptive state or bias estimate. Context IDs lie in
  `[0, context_count - 1]`.
- `x << n` is a **left shift** by `n` bit positions, which multiplies integer
  `x` by `2**n` without rounding: for example `5 << 2 = 5 * 4 = 20`.
- `x >> n` is a **right shift** by `n` bit positions. For non-negative `x` it
  is floor division by `2**n`: for example `13 >> 2 = floor(13 / 4) = 3`.
- `x & ((1 << n) - 1)` is a **low-bit mask**: `(1 << n) - 1` has its lowest `n`
  bits set to `1`, so the AND operation keeps only the low `n` bits of `x`,
  equal to `x` modulo `2**n`. For example `13 & 3 = 1`.
- `|` is bitwise OR. It packs two bit fields that occupy non-overlapping bit
  positions into one integer, equivalent to adding them when the fields do not
  overlap.
- `bit_length(n)` is the number of bits needed to represent a non-negative
  integer `n` without leading zeros; `bit_length(0) = 0`, `bit_length(5) = 3`.
- Rounding uses the shared round-half-away-from-zero tie rule defined in
  [fixedpoint-and-predictor-contracts.md](fixedpoint-and-predictor-contracts.md):
  exact half ties round to the farther-from-zero integer (for example
  `5 / 2` rounds to `3` and `-5 / 2` rounds to `-3`).

## Shared component contracts

External boundaries validate images, container headers and coder metadata;
internal mapper, context, backend and facade methods trust validated buffers,
cursors, ranges and stream state while keeping explicit integrity, alphabet and
lifecycle checks.

### ResidualMapper

A residual mapper is a deterministic invertible mapping between signed integer
residuals and the backend's symbol representation; it has no statistical state.

Supported shared mappings:

- `ZigzagMapper` (wire ID `zigzag`): maps residual `e` to non-negative symbol
  `M(e) = 2e` when `e >= 0`, and `M(e) = -2e - 1` when `e < 0`. This is the
  LOCO-I/JPEG-LS zigzag order of residuals `0, -1, 1, -2, 2, ...`: symbols
  `0, 1, 2, 3, 4, ...` map back to those residuals. In words, non-negative
  residuals take the even symbols and negative residuals take the odd symbols,
  so small-magnitude residuals become small non-negative integers.
- `HybridTokenMapper` (wire ID `hybrid_token`): represents a residual `r` by
  three components:
  - a magnitude **token**: `0` when `r == 0`, otherwise `bit_length(abs(r))`;
  - a **sign bit**: `0` for positive and `1` for negative when `r != 0`;
  - a **mantissa** of `token - 1` raw bits equal to the low `token - 1` bits of
    `abs(r)` (equivalently `abs(r) - (1 << (token - 1))`). For a non-zero
    magnitude, the token records the position of the implicit highest set
    `1` bit and the mantissa stores the remaining lower bits; for example
    `r = -5` has `abs(r) = 5` (`101` in binary), token `3`, sign `1` and
    mantissa `5 - 4 = 1` (the low two bits, `01`).

  It supports residuals in `[-255, 255]`, tokens `0..8` and alphabet size `9`.
  Decoder-side validation requires the token in `0..8`, the sign in `{0, 1}`,
  and the mantissa in `[0, (1 << (token - 1)) - 1]` for `token > 0`;
  `token == 0` requires `sign == 0` and `mantissa == 0` (zero tokens carrying
  sign or mantissa bits are rejected, so each residual has exactly one valid
  encoding).

### ContextModel

A context model computes an integer context ID from already reconstructed causal
pixels (quantized local gradients, activity/variance, optionally cross-channel
differences); the same immutable logic runs in encoder and decoder for all
selected backends. "Causal" means only samples already reconstructed before the
current cursor in the traversal order of
[causal-traversal.md](causal-traversal.md). Optional causal bias correction (a
running residual mean estimate) is applied before residual mapping and is
shared by all backends.

### EntropyBackend and facade

The backend (also called an **entropy backend**) is a pure symbol coder over
the selected symbol representation as defined in its individual ADR; it does
not read images and does not own context or mapper logic.

The facade is the high-level injected entropy coder at the codec boundary. It
exposes encode/decode residual operations taking the reconstructed image buffer
and cursor position, calls the context model and mapper, drives the injected
backend, and serializes coder metadata needed for decode.

### Shared context model (`shared_causal`) and bias correction

The default context model has stable wire ID `shared_causal` and
`context_count = 27`, producing context IDs in `[0, 26]`. It reads only the four
strictly causal neighbors `left` (value `a`), `north` (value `b`), `north_west`
(value `c`) and `north_east` (value `d`) through the shared causal-neighborhood
helper ([causal-traversal.md](causal-traversal.md)). These names refer to sample
values at offsets `(0, -1)` (left), `(-1, 0)` (north), `(-1, -1)` (north-west)
and `(-1, 1)` (north-east); out-of-bounds neighbors use the fixed boundary
fallback from that specification. Current pixels, future pixels/rows and later
channels are never read.

Define the dead-zone quantizer with `GRADIENT_DEAD_ZONE = 2` (in sample-value
units):

```text
q(v) = -1 if v < -2
        1 if v > 2
        0 otherwise
```

In words, differences within `[-2, 2]` are treated as flat and quantized to
`0`, larger negative differences to `-1`, and larger positive differences to
`1`; for example `q(-5) = -1`, `q(-2) = 0`, `q(3) = 1`.

Using gradients `D1 = north_east - north = d - b`,
`D2 = north - north_west = b - c` and `D3 = north_west - left = c - a` (each in
sample-value units), the context index is:

```text
context = (q(D1) + 1) * 9 + (q(D2) + 1) * 3 + (q(D3) + 1)
```

The three quantized gradients each take values `-1`, `0` or `1`; adding `1`
turns them into base-3 digits `0`, `1` or `2`. Multiplying the first digit by
`9 = 3**2`, the second by `3 = 3**1` and the third by `1 = 3**0` packs the digits
in mixed radix into the unique context ID `0..26`. For example, three flat
gradients `(0, 0, 0)` give `1*9 + 1*3 + 1 = 13`; `(-1, -1, -1)` gives `0`;
and `(1, 1, 1)` gives `2*9 + 2*3 + 2 = 26`.

Optional bias correction is disabled by default. When enabled, each context
maintains a per-image running raw-residual sum and count, `sum[ctx]` and
`count[ctx]`, both initialized to zero. The integer bias estimate is `0` while
the count is zero, otherwise `round_div(sum, count)` with round-half-away-from-zero
per [fixedpoint-and-predictor-contracts.md](fixedpoint-and-predictor-contracts.md).
It estimates the average systematic residual offset for that context.

Encoder applies `adjusted = raw_residual - bias_estimate(context)` before
residual mapping; decoder computes
`raw_residual = adjusted_residual + bias_estimate(context)` after inverse
mapping. Subtracting the bias centers the residuals around zero so they map to
smaller symbols; adding it back restores the true residual. With bias
correction disabled, residuals pass through unchanged.

When enabled, encoder and decoder update the context exactly once per processed
subpixel with the true raw residual, in identical processing order and after
encoding/decoding that residual:

```text
sum[context]   += raw_residual
count[context] += 1
if count[context] >= 256 (BIAS_RESCALE_THRESHOLD):
    sum[context]   = round_div(sum[context], 2)
    count[context] = max(1, count[context] // 2)
```

The rescale keeps the statistics bounded and responsive to recent residuals:
once at least `256` residuals have been accumulated, the sum is halved with the
same rounding rule and the count is floor-halved (`// 2`, floor division by `2`)
with a minimum of `1`. Both encoder and decoder perform the same rescale at the
same point, so their estimates stay identical.

Bias state is reset to zero sums/counts between images. The `256` threshold is
recorded in coder metadata as `bias_parameters.rescale_threshold`.

### Coder metadata JSON schema

The facade serializes coder metadata as compact sorted-key UTF-8 JSON (keys in
lexicographic order, separators `,` and `:` with no whitespace), with schema
version **1**. The exact top-level keys (all required, no missing, unexpected
or duplicate keys) and nested objects are:

```json
{
  "schema_version": 1,
  "context_model_id": "shared_causal",
  "context_model_config": {"context_count": 27},
  "mapper_id": "zigzag | hybrid_token",
  "backend_id": "golomb_rice | range | rans",
  "bias_correction": false,
  "bias_parameters": {"rescale_threshold": 256},
  "backend_metadata": "<canonical standard base64 ASCII of backend metadata bytes>"
}
```

Exact validation rules:

- `schema_version` must be the integer `1` (booleans are rejected);
  `context_model_id` must be a supported model ID (`shared_causal`);
  `context_model_config` must contain exactly `context_count`, a positive
  integer; `mapper_id` must be `zigzag` or `hybrid_token`; `backend_id` must be
  `golomb_rice`, `range` or `rans`.
- Backend-to-mapper compatibility is fixed: `golomb_rice` requires `zigzag`;
  `range` and `rans` (range asymmetric numeral systems) require `hybrid_token`.
  Metadata `mapper_id` must match the backend's required mapper and the injected
  mapper/backend.
- `bias_correction` is a JSON boolean; `bias_parameters` must contain exactly
  `rescale_threshold`, which must equal `256`.
- `backend_metadata` is a string decoded with strict base64 validation
  (characters must belong to the base64 alphabet, padding must be valid and
  whitespace is rejected) and must be canonical: re-encoding the decoded bytes
  with standard base64 must reproduce the exact string. The decoded bytes are
  passed verbatim to the backend decoder; backend metadata/tables are preserved
  verbatim in the container metadata section so their size stays part of
  compressed accounting per [container-format.md](container-format.md).
- Decoder metadata must match the injected context model ID, context count,
  mapper ID, backend ID and bias-correction flag; otherwise decoding fails
  before payload decoding.

The encoder can batch context computation for speed, but context math and
residual representation must match decoder streaming calculations exactly.

## Adaptive Golomb-Rice backend

Stable wire IDs: `backend_id = "golomb_rice"` and `mapper_id = "zigzag"`. It
uses the shared `ContextModel` IDs, optional bias correction, and
`ZigzagMapper` representation above. It is a pure `EntropyBackend` and does not
read pixels. The full JPEG-LS run mode and its MELCODE run-length alphabet
extension is not required initially because external JPEG-LS covers the
standard; it can be added later if flat-region losses matter. There is no bypass
stream: bypass encoding and decoding are unsupported and reject calls.

Golomb-Rice coding represents each non-negative mapped symbol `s` using two
parts: a unary **quotient** and a fixed-width binary **remainder** of `k` low
bits. The parameter `k` is adapted per context from the observed symbol
statistics. The adaptive state per context `ctx` is:

- `A[ctx]`: running accumulated symbol magnitude (a non-negative integer sum
  that starts at `1`);
- `N[ctx]`: running symbol count (a positive integer that starts at `1`);
- `k`: the number of low **remainder bits** used for the next symbol, an integer
  clamped to `[0, 12]` (`MAX_K = 12`).

Exact adaptive Golomb-Rice specification:

- For `context_count` contexts, initialize `A[ctx] = 1` and `N[ctx] = 1` for
  every context. This happens identically at encoder start and decoder start.
  Starting both at `1` avoids division by zero and gives a well-defined initial
  `k`.
- Before coding each symbol for `ctx`, derive `k` as the smallest integer
  `k >= 0` with `(N[ctx] << k) >= A[ctx]`, clamped to `[0, 12]`
  (`MAX_K = 12`), using integer shifts only: start at `k = 0` and increment
  while `k < 12` and `(N[ctx] << k) < A[ctx]`. Here `N[ctx] << k` is
  `N[ctx] * 2**k`, so the condition chooses the smallest power-of-two block size
  `2**k` whose `N` count covers the accumulated sum `A`. For example with
  `A = 5`, `N = 1`: `k = 0` gives `1 < 5`, `k = 1` gives `2 < 5`, `k = 2` gives
  `4 < 5`, and `k = 3` gives `8 >= 5`, so `k = 3`.
- Encode a non-negative mapped symbol `s` with the derived `k`:
  - write `quotient = s >> k` zero bits followed by one `1` bit (unary quotient
    terminated by `1`). The shift computes `floor(s / 2**k)`, the number of
    full `2**k` blocks in `s`; for example `s = 13`, `k = 2` gives quotient
    `13 >> 2 = 3`, written as `0001` (three zeros then a terminator `1`).
  - if `k > 0`, write `remainder = s & ((1 << k) - 1)` as exactly `k` bits
    MSB-first (most significant bit first). The mask keeps the low `k` bits of
    `s`, equal to `s mod 2**k`; for `s = 13`, `k = 2` the remainder is `1`,
    written in two bits as `01`. Together `0001` followed by `01` encodes `13`;
    for `k = 0` there are no remainder bits.
  - Then update the context: `A[ctx] += s`, `N[ctx] += 1`; if
    `N[ctx] >= 64` (`RESCALE_THRESHOLD`), rescale to
    `A[ctx] = max(1, A[ctx] // 2)` and `N[ctx] = max(1, N[ctx] // 2)` using
    floor division (`//`). The update happens after coding the current symbol.
    Once the count reaches `64`, halving both accumulators keeps them bounded
    and makes the estimates follow recent symbols while preserving their ratio;
    the minimum of `1` keeps both counters positive (for example `7 // 2 = 3`).
- Decode using the same derived `k`: count zero bits until a `1` bit to obtain
  `quotient`, then read `k` bits MSB-first as `remainder`; the symbol is
  `s = (quotient << k) | remainder`. The left shift multiplies `quotient` by
  `2**k` and the OR inserts the low `k` remainder bits, equivalent to
  `quotient * 2**k + remainder` (for example quotient `3`, `k = 2`, remainder
  `1` gives `(3 << 2) | 1 = 12 + 1 = 13`). Reject a decoded symbol outside
  `[0, alphabet_size - 1]` before updating context state; otherwise apply the
  same `A`/`N` update and `>= 64` rescale as the encoder.
- Bitstream packing is MSB-first within each byte: the first written bit goes
  into the most significant bit of the byte and later bits fill toward the low
  end. The final partial byte is padded with zero bits in the low positions
  (deterministic zero padding). Readers reject truncated or overrun payloads.
- Backend metadata is encoded as compact sorted-key UTF-8 JSON (keys sorted
  lexicographically, separators `,` and `:` with no whitespace) with exact
  required keys `version` (must equal `1`), `backend_id` (`"golomb_rice"`),
  `mapper_id` (`"zigzag"`), `context_count` (positive integer) and
  `alphabet_size` (positive integer; valid symbols lie in
  `[0, alphabet_size - 1]`); booleans are not accepted as integers.
  Unknown/missing keys, wrong version/IDs or non-positive counts are rejected on
  decode. Decoder metadata parsing explicitly rejects invalid UTF-8, duplicate
  keys and non-finite JSON constants, then validates the JSON object with the
  strict Golomb-Rice metadata schema; canonical byte encoding is not enforced
  (unlike [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md) and
  [container-format.md](container-format.md)), and the sorted-key compact form
  above is the encoder's deterministic serialization. This metadata becomes
  `backend_metadata` in the facade coder metadata above.
