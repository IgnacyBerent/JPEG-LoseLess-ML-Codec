# E-ADR-0001 — Selected entropy coders: two primary backends and one benchmark baseline

- **Category:** Entropy coding

## Context

The codec compares two high-efficiency entropy coding families against a
classical JPEG-LS-style baseline. This ADR is the single selection point for
the entropy coding models; generic composition, container, and benchmark ADRs
reference this document instead of listing concrete entropy coder names.

ANS/rANS and arithmetic/range coding are both well supported for lossless
residual coding, while adaptive Golomb-Rice provides a simple reference close to
JPEG-LS.

## Decision

Select three entropy backends, all built through the injected facade from
[E-ADR-0004](E0004-entropy-facade.md):

- **Primary backend 1:** context-conditioned rANS with hybrid integer coding —
  [E-ADR-0002](E0002-context-conditioned-rans.md)
- **Primary backend 2:** adaptive context-conditioned range coder —
  [E-ADR-0003](E0003-adaptive-range-coder.md)
- **Benchmark baseline:** adaptive context-conditioned Golomb-Rice —
  [E-ADR-0005](E0005-adaptive-golomb-rice.md)

Selection rules:

- Both primary backends are evaluated with every selected predictor
  ([P-ADR-0001](../predictors/P0001-selected-ml-predictors.md)) and with the
  LOCO-I/MED baseline.
- The adaptive Golomb-Rice backend is included as a benchmark baseline to
  validate residuals/context modeling against a JPEG-LS-style coder; it is still
  a valid selectable backend through the same interface.
- All backends use the shared `ContextModel` and backend-appropriate
  `ResidualMapper` defined in [E-ADR-0004](E0004-entropy-facade.md).
- Component IDs are stored in the container per
  [C-ADR-0003](../core/C0003-container-format-and-model-artifacts.md), and coder
  metadata/table overhead is included in benchmark comparisons per
  [C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).

## Consequences

- Two primary backends provide an ANS-vs-arithmetic entropy comparison while
  the Golomb-Rice baseline gives a simple JPEG-LS-style reference.
- Generic core/facade ADRs can reference this selection ADR instead of duplicating
  the model list.
- Adding or replacing an entropy backend starts by updating this ADR and adding
  an individual backend ADR.

## References

- Duda, *Asymmetric numeral systems*, arXiv:1311.2540, 2013.
- *Comparison of entropy coders for lossless grayscale image compression*,
  CDICS 2023.
- *LOCO-ANS: An Optimization of JPEG-LS Using an Efficient and Low-Complexity
  Coder Based on ANS*, IEEE Access 2021.
- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025.
