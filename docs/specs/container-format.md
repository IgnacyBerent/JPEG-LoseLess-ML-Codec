# Container format specification

Governing ADR: [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md).

A `.mjc` container is one self-contained binary file (version **2**) holding a
JSON header, a coder metadata section and an encoded image payload. All length
fields are byte counts. Multi-byte integers are big-endian (most significant
byte first). Text is UTF-8 encoded JSON.

## Version 2 byte layout

```text
magic bytes "MJPG" (4 bytes)
| header length (4-byte big-endian unsigned integer)
| UTF-8 JSON header (header length bytes)
| coder metadata section (coder_metadata_length bytes)
| payload (payload_length bytes)
```

The 4-byte header length counts only the JSON header bytes that follow it; it
does not include the magic bytes, the length field itself, the coder metadata
or the payload. The coder metadata length and payload length are declared in the
JSON header; their byte ranges are described under framing below.

## Header JSON schema and canonical serialization

The header is a UTF-8 JSON object with the exact keys emitted on write:

```text
version, width, height, channels, bit_depth, predictor, context_model,
entropy, model_id, model_version, model_hash, coder_metadata_length,
payload_length, crc32, extra
```

Field units and meanings:

- `version` is the container version integer (`2` for this layout).
- `width` and `height` are the image dimensions in pixels; `channels` is `3`
  (G, R, B in canonical order, see
  [causal-traversal.md](causal-traversal.md)).
- `bit_depth` is the number of bits per sample, in the range `[1, 16]` for the
  header schema.
- `predictor`, `context_model` and `entropy` are stable component wire IDs
  (listed below).
- `coder_metadata_length` and `payload_length` are byte lengths of the two
  sections that follow the header.
- `crc32` is a 32-bit cyclic redundancy check (CRC-32) checksum of the payload
  bytes, stored as an unsigned 32-bit integer.
- `model_id`, `model_version` and `model_hash` reference an external model
  artifact; they are optional only for the model-free `loco_i` predictor.
- `extra` is an optional JSON object for additional metadata.

Canonical writer rules:

- Keys are sorted in lexicographic order, separators between keys/values and
  items are the compact forms `,` and `:` with no whitespace, non-ASCII
  characters are escaped as `\uXXXX` escape sequences, non-finite numbers
  (`NaN`, `Infinity`, `-Infinity`) are disallowed, and the JSON text is encoded
  as UTF-8.
- No timestamps or floating-point values may appear; identical inputs must
  produce byte-identical files across locales and platforms.
- The encoded header length must fit in the unsigned 4-byte field
  (`<= 0xFFFFFFFF`, 4,294,967,295 bytes).

Decoder JSON rules:

- The header must decode as a JSON object; duplicate keys, invalid UTF-8,
  invalid JSON and non-finite JSON constants are rejected. Duplicate keys are
  rejected because accepting the first or last occurrence would make the
  decoded header ambiguous between readers.
- Unknown header keys are rejected.
- The required non-model keys are `version`, `width`, `height`, `channels`,
  `bit_depth`, `predictor`, `context_model`, `entropy`,
  `coder_metadata_length`, `payload_length` and `crc32`.
- The model reference keys are `model_id`, `model_version` and `model_hash`;
  `extra` is optional.
- `extra` is either `null`/absent or a JSON object whose values may contain only
  `null`, booleans, integers, strings, arrays and objects with string keys.
  Floating-point values anywhere in `extra`, including nested arrays or
  objects, are rejected.
- Integer header fields must be JSON integers, not booleans (JSON booleans are
  not accepted as integers):
  - `version == 2`;
  - `width >= 1` and `height >= 1`;
  - `channels == 3`;
  - `bit_depth` in `[1, 16]`;
  - `coder_metadata_length >= 0` and `payload_length >= 0`;
  - `crc32` in `[0, 0xFFFFFFFF]`.
- Stable component IDs are:
  - `predictor`: one of `loco_i`, `linear`, `gbdt`, `masked_cnn`;
  - `context_model`: exactly `shared_causal`;
  - `entropy`: one of `golomb_rice`, `range`, `rans`.
- Model reference rules:
  - `loco_i` requires all three model fields to be absent or `null`;
  - each ML (machine-learning) predictor (`linear`, `gbdt`, `masked_cnn`)
    requires all three non-empty string fields, with `model_id` equal to the
    predictor ID, `model_version` matching `[A-Za-z0-9][A-Za-z0-9._-]*`, and
    `model_hash` being exactly 64 lowercase hexadecimal characters
    (`[0-9a-f]{64}`) holding the SHA-256 content hash of the model artifact.
    The hexadecimal hash encodes the 256-bit SHA-256 digest as 64 hexadecimal
    digits.

## Framing, integrity and validation order

- The file must begin with the 4 ASCII magic bytes `MJPG` (for example byte
  `0x4D` for `M`), followed by the 4-byte big-endian header length and that many
  header bytes.
- The bytes remaining after the header must equal exactly
  `coder_metadata_length + payload_length`; trailing bytes, truncated metadata
  and truncated payloads are rejected. The coder metadata section is the first
  `coder_metadata_length` bytes after the header and the payload is the
  remaining `payload_length` bytes.
- The `crc32` field must equal the CRC-32 checksum of the payload bytes only,
  as an unsigned 32-bit integer: `zlib.crc32(payload) & 0xFFFFFFFF`. The mask
  `& 0xFFFFFFFF` keeps the low 32 bits of the checksum; the header, coder
  metadata, magic bytes and length fields are not included in the checksum.
- All header, identifier, model reference, length, framing and CRC validation
  completes before any coder metadata or pixel decoding. Readers return the
  reconstructed coder metadata bytes and payload bytes only after validation.
- Writers validate public arguments through the strict header schema before
  constructing the validated header value, then validate the constructed header,
  lengths and CRC before writing any bytes.
