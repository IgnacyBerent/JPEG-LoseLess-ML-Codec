# Architecture decision records — codec

Decisions that shape the lossless image codec. Each decision lives in its own
file under a category folder.

## Categories

- [`core/`](core/) — codec composition, causality, container format, determinism and evaluation
- [`entropy/`](entropy/) — residual representation, context modeling and entropy coders
- [`predictors/`](predictors/) — pixel prediction models

## Index

### Core

| ID            | Decision                                                                                                  |
| ------------- | --------------------------------------------------------------------------------------------------------- |
| CORE-ADR-0001 | [Codec dependency injection](core/0001-codec-dependency-injection.md)                                    |
| CORE-ADR-0002 | [Causal traversal and color-channel order](core/0002-causal-traversal-and-channel-order.md)              |
| CORE-ADR-0003 | [Container format and model artifacts](core/0003-container-format-and-model-artifacts.md)                |
| CORE-ADR-0004 | [Determinism and quantized inference](core/0004-determinism-and-quantized-inference.md)                   |
| CORE-ADR-0005 | [Training, evaluation and benchmark protocol](core/0005-training-evaluation-and-benchmark-protocol.md)    |
| CORE-ADR-0006 | [ML libraries and model serialization](core/0006-ml-libraries-and-model-serialization.md)                 |

### Entropy

| ID         | Decision                                                                                              |
| ---------- | ----------------------------------------------------------------------------------------------------- |
| E-ADR-0001 | [Context-conditioned rANS with hybrid integer coding](entropy/0001-context-conditioned-rans.md)        |
| E-ADR-0002 | [Adaptive context-conditioned range coder](entropy/0002-adaptive-range-coder.md)                      |
| E-ADR-0003 | [Entropy facade: residual mapper, context model and backend](entropy/0003-entropy-facade.md)          |
| E-ADR-0004 | [Adaptive Golomb-Rice baseline](entropy/0004-adaptive-golomb-rice.md)                                 |

### Predictors

| ID         | Decision                                                                                                          |
| ---------- | ----------------------------------------------------------------------------------------------------------------- |
| P-ADR-0001 | [Context-conditioned linear regression predictor](predictors/0001-context-conditioned-linear-regression.md)       |
| P-ADR-0002 | [Gradient-boosted tree ensemble predictor](predictors/0002-gradient-boosted-tree-ensemble.md)                     |
| P-ADR-0003 | [Masked CNN predictor](predictors/0003-masked-cnn-predictor.md)                                                   |
| P-ADR-0004 | [Per-channel model artifacts](predictors/0004-per-channel-model-artifacts.md)                                     |
| P-ADR-0005 | [Shared ML predictor target, features and interface contract](predictors/0005-shared-ml-predictor-contract.md)     |

## Scope and constraints

- The assignment requires more sophisticated prediction than LOCO-I/JPEG-LS
  and at least three different types of machine learning methods.
- Own methods are trained and evaluated only on the provided dataset images;
  no unseen test images are used for evaluating the custom methods.
- Predictors and entropy coders are independent, dependency-injected
  components so any predictor can be combined with any entropy coder.
- There are 4 predictor choices (LOCO-I + 3 ML methods) and 3 entropy coders
  (rANS, adaptive range coder, adaptive Golomb-Rice) — 12 custom codec
  combinations, plus 6 existing benchmark baselines.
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
