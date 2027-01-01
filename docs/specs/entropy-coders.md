# Entropy coder specification

Governing ADRs: [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md) and
[E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md). Cross-references:
[C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md),
[C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md),
[C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and
[causal-traversal.md](causal-traversal.md).

## Shared component contracts

### ResidualMapper

Deterministic invertible mapping between signed integer residuals and the
backend's symbol representation; no statistical state. Supported shared
mappings:

- `ZigzagMapper` (wire ID `zigzag`): `M(e) = 2e` for `e >= 0`,
  `M(e) = -2e - 1` for `e < 0`, giving the LOCO-I/JPEG-LS order
  `0, -1, 1, -2, 2, ...`;
- `HybridTokenMapper` (wire ID `hybrid_token`): magnitude token
  `0` if `r == 0` else `bit_length(abs(r))`, a sign bit (`0` positive,
  `1` negative) when `r != 0`, and `token - 1` mantissa/raw bits equal to the
  low `token - 1` bits of `abs(r)` (equivalently
  `abs(r) - (1 << (token - 1))`). It supports residuals in `[-255, 255]`,
  tokens `0..8` and alphabet size `9`. Decoder-side validation requires the
  token in `0..8`, `sign` in `{0, 1}`, and a mantissa in
  `[0, (1 << (token - 1)) - 1]` for `token > 0`; `token == 0` requires
  `sign == 0` and `mantissa == 0` (zero tokens carrying sign or mantissa bits
  are rejected).

### ContextModel

Computes an integer context id from already reconstructed causal pixels
(quantized local gradients, activity/variance, optionally cross-channel
differences); the same immutable logic runs in encoder and decoder for all
selected backends. Optional causal bias correction (running residual mean
estimate) is applied before residual mapping and is shared by all backends.

### EntropyBackend and facade

The backend is a pure symbol coder over the selected representation as defined
in its individual ADR; it does not read images and does not own context or mapper
logic. The facade exposes high-level encode/decode residual operations taking
the reconstructed image buffer and position, calls the context model and mapper,
drives the injected backend, and serializes coder metadata needed for decode.

### Shared context model (`shared_causal`) and bias correction

The default context model has stable wire ID `shared_causal` and
`context_count = 27`, producing context IDs in `[0, 26]`. It reads only the four
strictly causal neighbors `left` (`a`), `north` (`b`), `north_west` (`c`) and
`north_east` (`d`) through the shared causal-neighborhood helper
([causal-traversal.md](causal-traversal.md)). Current pixels, future pixels/rows
and later channels are never read.

Define the dead-zone quantizer with `GRADIENT_DEAD_ZONE = 2`:

```text
q(v) = -1 if v < -2
       1 if v > 2
       0 otherwise
```

Using gradients `D1 = north_east - north = d - b`,
`D2 = north - north_west = b - c` and `D3 = north_west - left = c - a`, the
context index is:

```text
context = (q(D1) + 1) * 9 + (q(D2) + 1) * 3 + (q(D3) + 1)
```

Optional bias correction is disabled by default; when enabled, each context
maintains a per-image running raw-residual sum and count initialized to zero.
The integer bias estimate is `0` while the count is zero, otherwise
`round_div(sum, count)` with round-half-away-from-zero per
[fixedpoint-and-predictor-contracts.md](fixedpoint-and-predictor-contracts.md).
Encoder applies `adjusted = raw_residual - bias_estimate(context)` before
residual mapping; decoder computes
`raw_residual = adjusted_residual + bias_estimate(context)` after inverse
mapping. With bias correction disabled, residuals pass through unchanged.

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

Bias state is reset to zero sums/counts between images (`reset_bias`). The
`256` threshold is recorded in coder metadata as
`bias_parameters.rescale_threshold`.

### Coder metadata JSON schema

The facade serializes coder metadata as compact sorted-key UTF-8 JSON using
`sort_keys=True` and `separators=(",", ":")`, with schema version **1**. The
exact top-level keys (all required, no missing/unexpected/duplicate keys) and
nested objects are:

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
  `range` and `rans` require `hybrid_token`. Metadata `mapper_id` must match
  the backend's required mapper and the injected mapper/backend.
- `bias_correction` is a JSON boolean; `bias_parameters` must contain exactly
  `rescale_threshold`, which must equal `256`.
- `backend_metadata` is a string decoded with strict base64 validation
  (`validate=True`) and must be canonical: re-encoding the decoded bytes with
  standard base64 must reproduce the exact string. The decoded bytes are passed
  verbatim to the backend decoder; backend metadata/tables are preserved
  verbatim in the container metadata section so their size stays part of
  compressed accounting per [container-format.md](container-format.md).
- Decoder metadata must match the injected context model ID, context count,
  mapper ID, backend ID and bias-correction flag; otherwise decoding fails
  before payload decoding.

The encoder can batch context computation for speed, but context math and
residual representation must match decoder streaming calculations exactly.

## Adaptive Golomb-Rice backend

Stable wire IDs: `backend_id = "golomb_rice"` and `mapper_id = "zigzag"`. It
uses the shared `ContextModel` ids, optional bias correction, and
`ZigzagMapper` representation above. It is a pure `EntropyBackend` and does not
read pixels. The full JPEG-LS run mode/MELCODE alphabet extension is not
required initially because external JPEG-LS covers the standard; it can be added
later if flat-region losses matter. There is no bypass stream: `encode_bypass`
and `decode_bypass` are unsupported and reject calls.

Exact adaptive Golomb-Rice specification:

- For `context_count` contexts, initialize `A[ctx] = 1` and `N[ctx] = 1` for
  every context. This happens identically at encoder start and decoder start.
- Before coding each symbol for `ctx`, derive `k` as the smallest integer
  `k >= 0` with `(N[ctx] << k) >= A[ctx]`, clamped to `[0, 12]`
  (`MAX_K = 12`), using integer shifts only: start at `k = 0` and increment
  while `k < 12` and `(N[ctx] << k) < A[ctx]`.
- Encode a non-negative mapped symbol `s` with the derived `k`:
  - write `quotient = s >> k` zero bits followed by one `1` bit (unary quotient
    terminated by `1`);
  - if `k > 0`, write `remainder = s & ((1 << k) - 1)` as exactly `k` bits
    MSB-first.
  - Then update the context: `A[ctx] += s`, `N[ctx] += 1`; if
    `N[ctx] >= 64` (`RESCALE_THRESHOLD`), rescale to
    `A[ctx] = max(1, A[ctx] // 2)` and `N[ctx] = max(1, N[ctx] // 2)` using
    floor division.
- Decode using the same derived `k`: count zero bits until a `1` bit to obtain
  `quotient`, then read `k` bits MSB-first as `remainder`; the symbol is
  `s = (quotient << k) | remainder`. Reject a decoded symbol outside
  `[0, alphabet_size - 1]` before updating context state; otherwise apply the
  same `A`/`N` update and `>= 64` rescale as the encoder.
- Bitstream packing is MSB-first within each byte. The final partial byte is
  padded with zero bits in the low positions (deterministic zero padding).
  Readers reject truncated or overrun payloads.
- Backend metadata is encoded as compact sorted-key UTF-8 JSON
  (`sort_keys=True`, `separators=(",", ":")`) with exact required keys
  `version` (must equal `1`), `backend_id` (`"golomb_rice"`), `mapper_id`
  (`"zigzag"`), `context_count` (positive integer) and `alphabet_size`
  (positive integer); booleans are not accepted as integers. Unknown/missing
  keys, wrong version/IDs or non-positive counts are rejected on decode.
  Decoder metadata parsing explicitly rejects invalid UTF-8, duplicate keys and
  non-finite JSON constants, then validates the JSON object with the strict
  Golomb-Rice metadata schema; canonical byte encoding is not enforced (unlike
  [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md) and
  [container-format.md](container-format.md)), and the sorted-key compact form
  above is the encoder's deterministic serialization. This metadata becomes
  `backend_metadata` in the facade coder metadata above.
