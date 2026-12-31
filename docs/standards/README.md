# Codec standards

Normative rules this project follows when changing the codec. Standards are
policy: they prescribe what code, docstrings and tests must do. Architectural
context and rationale live in the [architecture decision records](../adr/README.md);
standards must not restate those decisions, and a module implementing a decision
cites its governing ADR in its module docstring.

| Standard                    | Covers                                                                                         |
| --------------------------- | ---------------------------------------------------------------------------------------------- |
| [Code](code.md)             | Naming, package boundaries, causality, deterministic inference, DI, container validation, layout |
| [Docstrings](docstrings.md) | Google style, the code-versus-Markdown boundary, module pointers to ADRs                       |
| [Testing](testing.md)       | Tiers, markers, fixtures/factories, test quality, commands, CI behaviour, bug-loop rule        |

The decisions behind these rules are indexed in the
[ADR README](../adr/README.md), with categories for
[core](../adr/core/), [entropy](../adr/entropy/) and
[predictors](../adr/predictors/). When a standard and an ADR appear to
disagree, stop and reconcile them deliberately instead of silently following one.
