# Architecture decision records — codec

Decisions that shape the lossless image codec. Each decision lives in its own
file under a category folder with category-prefixed numbering.

## Categories

- [`core/`](core/) — codec composition, causality, container format, determinism and evaluation (`C-ADR-NNNN`)
- [`entropy/`](entropy/) — residual representation, context modeling and entropy coders (`E-ADR-NNNN`)
- [`predictors/`](predictors/) — pixel prediction models (`P-ADR-NNNN`)

Normative wire formats, JSON schemas, deterministic formulas and packing rules
referenced by these decisions live in the [specifications index](../specs/README.md).

## Index

### Core

| ID         | Decision                                                                                                    |
| ---------- | ----------------------------------------------------------------------------------------------------------- |
| [C-ADR-0001](core/C0001-codec-dependency-injection.md) | [Codec dependency injection](core/C0001-codec-dependency-injection.md)                                      |
| [C-ADR-0002](core/C0002-causal-traversal-and-channel-order.md) | [Causal traversal and color-channel order](core/C0002-causal-traversal-and-channel-order.md)                |
| [C-ADR-0003](core/C0003-container-format-and-model-artifacts.md) | [Container format and model artifacts](core/C0003-container-format-and-model-artifacts.md)                  |
| [C-ADR-0004](core/C0004-determinism-and-quantized-inference.md) | [Determinism and quantized inference](core/C0004-determinism-and-quantized-inference.md)                     |
| [C-ADR-0005](core/C0005-training-evaluation-and-benchmark-protocol.md) | [Training, evaluation and benchmark protocol](core/C0005-training-evaluation-and-benchmark-protocol.md)      |
| [C-ADR-0006](core/C0006-ml-libraries-and-model-serialization.md) | [ML libraries and model serialization](core/C0006-ml-libraries-and-model-serialization.md)                   |
| [C-ADR-0007](core/C0007-edge-validation-and-trusted-contracts.md) | [Edge validation boundaries and trusted contracts](core/C0007-edge-validation-and-trusted-contracts.md) |
| [C-ADR-0008](core/C0008-composition-session-and-codec-lifecycle.md) | [Per-run composition sessions and codec lifecycle](core/C0008-composition-session-and-codec-lifecycle.md) |

### Entropy

| ID         | Decision                                                                                             |
| ---------- | ---------------------------------------------------------------------------------------------------- |
| [E-ADR-0001](entropy/E0001-selected-entropy-coders.md) | [Selected entropy coders](entropy/E0001-selected-entropy-coders.md)                                 |
| [E-ADR-0002](entropy/E0002-context-conditioned-rans.md) | [Context-conditioned rANS with hybrid integer coding](entropy/E0002-context-conditioned-rans.md)     |
| [E-ADR-0003](entropy/E0003-adaptive-range-coder.md) | [Adaptive context-conditioned range coder](entropy/E0003-adaptive-range-coder.md)                   |
| [E-ADR-0004](entropy/E0004-entropy-facade.md) | [Entropy facade: residual mapper, context model and backend](entropy/E0004-entropy-facade.md)       |
| [E-ADR-0005](entropy/E0005-adaptive-golomb-rice.md) | [Adaptive Golomb-Rice baseline](entropy/E0005-adaptive-golomb-rice.md)                              |

### Predictors

| ID         | Decision                                                                                                        |
| ---------- | --------------------------------------------------------------------------------------------------------------- |
| [P-ADR-0001](predictors/P0001-selected-ml-predictors.md) | [Selected ML predictors](predictors/P0001-selected-ml-predictors.md)                                            |
| [P-ADR-0002](predictors/P0002-context-conditioned-linear-regression.md) | [Context-conditioned linear regression predictor](predictors/P0002-context-conditioned-linear-regression.md)     |
| [P-ADR-0003](predictors/P0003-gradient-boosted-tree-ensemble.md) | [Gradient-boosted tree ensemble predictor](predictors/P0003-gradient-boosted-tree-ensemble.md)                   |
| [P-ADR-0004](predictors/P0004-masked-cnn-predictor.md) | [Masked CNN predictor](predictors/P0004-masked-cnn-predictor.md)                                                |
| [P-ADR-0005](predictors/P0005-per-channel-model-artifacts.md) | [Per-channel model artifacts](predictors/P0005-per-channel-model-artifacts.md)                                   |
| [P-ADR-0006](predictors/P0006-shared-ml-predictor-contract.md) | [Shared ML predictor target, features and interface contract](predictors/P0006-shared-ml-predictor-contract.md) |

## Scope and constraints

- The assignment requires more sophisticated prediction than LOCO-I/JPEG-LS
  and at least three different types of machine learning methods.
- Own methods are trained and evaluated only on the provided dataset images;
  no unseen test images are used for evaluating the custom methods.
- Predictors and entropy coders are independent, dependency-injected
  components so any predictor can be combined with any entropy coder.
- Entropy coder selection is defined in [E-ADR-0001](entropy/E0001-selected-entropy-coders.md);
  ML predictor selection is defined in [P-ADR-0001](predictors/P0001-selected-ml-predictors.md).
- Encoding and decoding must be bit-exact and strictly causal: at pixel
  `(row, col, channel)` only already reconstructed values may be used.

## Format

```markdown
# <PREFIX>-ADR-NNNN — The decision, as a sentence

- **Category:** Core | Entropy coding | Predictor models

## Context

## Decision

## Consequences

## References
```

ADRs record decisions, context and rationale; exhaustive formats, schemas and
algorithms belong in linked [specifications](../specs/README.md).
