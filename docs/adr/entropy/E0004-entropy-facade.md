# E-ADR-0004 — EntropyCoder is a facade composing residual mapper, context model and backend

- **Category:** Entropy coding

## Context

Residual representation and context selection are conceptually part of the
entropy coding stage. Shared context modeling keeps entropy-coder comparisons
fair, while the selected entropy backends
([E-ADR-0001](E0001-selected-entropy-coders.md)) may use different symbol
representations (zigzag unsigned integers versus hybrid token/sign/mantissa
symbols). Putting image- or pixel-specific logic inside a low-level bit coder
would make backends hard to reuse and test.

## Decision

Treat the injected `EntropyCoder` as a high-level facade composed of three
injected components:

```text
EntropyCoder (facade)
├── ResidualMapper (backend-appropriate representation)
├── ContextModel (shared causal context)
└── EntropyBackend (selected per selection ADR)
```

Responsibilities:

- **ResidualMapper**: deterministic invertible mapping between signed integer
  residuals and the backend's symbol representation; no statistical state.
  Supported shared mappings:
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
- **ContextModel**: computes an integer context id from already reconstructed
  causal pixels (quantized local gradients, activity/variance, optionally
  cross-channel differences); same immutable logic runs in encoder and decoder
  for all selected backends. Optional causal bias correction (running residual
  mean estimate) is applied before residual mapping and is shared by all
  backends.
- **EntropyBackend**: pure symbol coder over the selected representation; its
  concrete implementation is defined in the backend's individual ADR
  (selected in [E-ADR-0001](E0001-selected-entropy-coders.md)). Backends do not
  read images and do not own context or mapper logic.
- **Facade**: exposes high-level encode/decode residual operations taking the
  reconstructed image buffer and position, calls context model and mapper,
  drives the injected backend, and serializes coder metadata needed for decode.

### Shared context model (`shared_causal`) and bias correction

The default context model has stable wire ID `shared_causal` and
`context_count = 27`, producing context IDs in `[0, 26]`. It reads only the four
strictly causal neighbors `left` (`a`), `north` (`b`), `north_west` (`c`) and
`north_east` (`d`) through the shared causal-neighborhood helper
([C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md)). Current
pixels, future pixels/rows and later channels are never read.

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
[C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md). Encoder
applies `adjusted = raw_residual - bias_estimate(context)` before residual
mapping; decoder computes `raw_residual = adjusted_residual + bias_estimate(context)`
after inverse mapping. With bias correction disabled, residuals pass through
unchanged.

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
  compressed accounting per [C-ADR-0003](../core/C0003-container-format-and-model-artifacts.md).
- Decoder metadata must match the injected context model ID, context count,
  mapper ID, backend ID and bias-correction flag; otherwise decoding fails
  before payload decoding.

Encoder can batch context computation for speed, but context math and residual
representation match decoder streaming calculations exactly.

## Consequences

- All selected entropy coders share exact context ids and optional bias
  correction for a fair comparison.
- Backends that share a mapper share its exact symbol representation; backend-
  specific mapping choice is documented in its individual ADR.
- Backend implementations stay pure and independently testable.
- Swapping context model or mapper later requires no backend changes.
- The decoder needs a streaming residual API because contexts depend on pixels
  reconstructed by the codec loop.
- Context model must be strictly causal and tested against future-pixel access
  ([C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md)).
- Coder metadata is part of the bitstream contract: changing its schema,
  canonical JSON/base64 encoding, context formula or bias update order requires
  matching encoder/decoder changes.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
- *LOCO-ANS: An Optimization of JPEG-LS Using an Efficient and Low-Complexity
  Coder Based on ANS*, IEEE Access 2021.
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025.
