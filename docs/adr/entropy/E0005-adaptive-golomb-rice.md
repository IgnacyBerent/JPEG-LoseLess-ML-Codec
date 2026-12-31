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
  bits (with deterministic parameter clamps and accumulator rescaling).
- Encoder and decoder update all context statistics in identical order.
- Implement as a pure `EntropyBackend`; it does not read pixels. The full
  JPEG-LS run mode/MELCODE alphabet extension is not required initially because
  external JPEG-LS covers the standard; it can be added later if flat-region
  losses matter. There is no bypass stream: `encode_bypass` and `decode_bypass`
  are unsupported and reject calls.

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
  Decoder metadata parsing uses plain `json.loads` and therefore does not
  enforce canonical byte encoding or duplicate-key rejection (unlike
  [E-ADR-0004](E0004-entropy-facade.md) and
  [C-ADR-0003](../core/C0003-container-format-and-model-artifacts.md)); the
  sorted-key compact form above is the encoder's deterministic serialization.
  This metadata becomes `backend_metadata` in the facade coder metadata of
  [E-ADR-0004](E0004-entropy-facade.md).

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
  contract; a decoder must reproduce them exactly.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- ISO/IEC 14495-1 / ITU-T T.87, *JPEG-LS lossless and near-lossless image
  compression*, 1998.
- *Recent Developments in Context-Based Predictive Techniques for Lossless
  Image Compression*, The Computer Journal, 1997.
- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
