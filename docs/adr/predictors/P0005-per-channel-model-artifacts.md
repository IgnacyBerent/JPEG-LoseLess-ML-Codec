# P-ADR-0005 — Per-channel model artifacts bundled under one predictor method

- **Category:** Predictor models

## Context

The codec processes channels progressively `G → R → B`
([C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md)), so
available features differ by channel: G has spatial neighbors only, R also has
G, and B also has G and R. Training separate models per channel lets each model
specialize to its feature availability and residual statistics. Users still
select ML predictor methods conceptually as the three methods from
[P-ADR-0001](P0001-selected-ml-predictors.md), not as nine separate predictor
choices.

## Decision

A predictor **method** is a bundle of three channel-specific models:

- every selected ML predictor method
  ([P-ADR-0001](P0001-selected-ml-predictors.md)) is exposed by the
  codec/registry as one conceptual predictor ID;
- each method trains separate models for channels `G`, `R`, `B`;
- therefore **9 physical model artifacts** total: `3 methods × 3 channels`;
- context-conditioned predictor context regression heads
  ([P-ADR-0002](P0002-context-conditioned-linear-regression.md)) are stored
  inside each channel model artifact as parameter blocks/estimators, not as
  separate deployed artifact files;
- the codec/CLI selects one predictor method ID and the loader transparently
  loads all three channel artifacts as one bundle.

Artifact layout is centralized under `models/`, e.g.:

```text
models/
└── <predictor-method>/
    └── <version>/
        ├── G.<ext>
        ├── R.<ext>
        ├── B.<ext>
        └── metadata.json
```

Bundle metadata carries method ID, version and hash for container references
([C-ADR-0003](../core/C0003-container-format-and-model-artifacts.md));
serialization follows
[C-ADR-0006](../core/C0006-ml-libraries-and-model-serialization.md). All three
channel artifacts must match bundle metadata.

Training happens once per `(method, channel)`. Trained artifacts are reused
across all selected entropy coders; changing entropy coder does not require
retraining.

## Consequences

- Conceptual ML predictor count remains 3
  ([P-ADR-0001](P0001-selected-ml-predictors.md)); physical ML artifacts are 9
  and training requires 9 fits.
- Per-channel specialization can improve prediction but triples model storage.
- All three channel artifacts and metadata/checksums must be validated for
  bundle consistency before decoding.
- Changing channel order or color transform requires retraining all bundles.

## References

- Kim et al., *Channel-Wise Progressive Learning for Lossless Image
  Compression*, ICIP 2020.
- Kim et al., *Lossless Image Compression by Joint Prediction of Pixel and
  Context Using Duplex Neural Networks*, IEEE Access 2021.
- Rhee et al., *A Learned Pixel-by-Pixel Lossless Image Compression Method with
  59K Parameters and Parallel Decoding (LPPLIC)*, arXiv:2212.01185, 2022.
