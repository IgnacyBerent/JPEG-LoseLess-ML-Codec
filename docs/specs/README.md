# Codec specifications

Normative wire formats, schemas and deterministic formulas referenced by the
architecture decision records. ADRs record decisions, context, alternatives and
consequences; these specifications hold the exact contracts that encoders and
decoders must reproduce. Changing a specification changes the bitstream or model
contract and follows the governing ADRs.

Specifications are written to be readable by someone new to the codec: terms,
symbols and units (pixels, samples, bits, rows, columns, channels and cursor
positions) are defined before use, and non-obvious formulas, offsets, rounding
and bit operations include plain-language explanations and concrete examples.
Documentation style rules live in the
[docstring standard](../standards/docstrings.md#documentation-quality).

| Specification                                                                               | Normative content                                                                                                                         | Governing ADRs                     |
| ------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| [causal-traversal.md](causal-traversal.md)                                                   | Canonical buffers, channel order, causal offsets and boundary fallback                                                                     | C-ADR-0002                         |
| [container-format.md](container-format.md)                                                   | `.mjc` version 2 byte layout, header JSON schema, model reference rules, framing and validation order                                      | C-ADR-0003                         |
| [entropy-coders.md](entropy-coders.md)                                                       | Facade component contracts, residual mappers, shared context and bias math, coder metadata schema, Golomb-Rice packing and state rules      | E-ADR-0004, E-ADR-0005             |
| [fixedpoint-and-predictor-contracts.md](fixedpoint-and-predictor-contracts.md)               | Rounding, saturation and overflow rules, fixed-point helpers, shared predictor target and feature order/formulas                            | C-ADR-0004, P-ADR-0006             |
