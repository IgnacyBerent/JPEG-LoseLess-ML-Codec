# Codec standards

Normative rules this project follows when changing the codec. Standards are
policy: they prescribe what code, docstrings and tests must do. Architectural
decisions and their context/rationale live in the
[architecture decision records](../adr/README.md); exact wire formats, JSON
schemas, formulas and algorithm contracts live in
[specifications](../specs/README.md). Standards must not restate those decisions
or spec details; link them instead. A module implementing a decision cites its
governing ADR in its module docstring.

| Standard                    | Covers                                                                                         |
| --------------------------- | ---------------------------------------------------------------------------------------------- |
| [Code](code.md)             | Naming, package boundaries, causality, deterministic inference, DI, container validation, layout |
| [Docstrings](docstrings.md) | Google style, the code-versus-Markdown boundary, notation/units and examples, module pointers to ADRs |
| [Testing](testing.md)       | Tiers, markers, fixtures/factories, test quality, commands, CI behaviour, bug-loop rule        |

The decisions behind these rules are indexed in the
[ADR README](../adr/README.md), with categories for
[core](../adr/core/), [entropy](../adr/entropy/) and
[predictors](../adr/predictors/). Normative spec details are indexed in the
[specifications README](../specs/README.md). When a standard, ADR or spec
appears to disagree, stop and reconcile them deliberately instead of silently
following one.
