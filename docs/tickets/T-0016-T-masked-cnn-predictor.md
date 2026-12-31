# T-0016-T — Tests for masked CNN predictor

- **Type:** tests
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Add tests only for the masked CNN predictor, quantization/integer inference and `masked_cnn` bundle delivered by [T-0016](T-0016-masked-cnn-predictor.md).

## Context

These tests pin causal mask semantics, quantization determinism, lazy torch boundary and torch-safe artifact loading. Follow [testing standards](../standards/testing.md); guard PyTorch-dependent tests with explicit `skipif` reasons and never import torch at test-module import time.

## In scope

- Unit tests for architecture/config/grid acceptance (16 configs), causal mask behavior, int16 scale/quantization/rounding and integer inference.
- Unit tests for predictor ID/protocol, batch/stream parity, no-future-access and lazy torch boundary.
- Unit tests for torch save/load boundary and `weights_only=True` usage where torch available (guarded).
- Static checks for no torch/float forward calls in deployed inference, lazy imports, package direction/ADR citations.

## Requirements

- **Unit tier (unmarked):**
  - Config construction supports 16 grid configurations from [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md): layers 2/3, hidden 32/64, loss L1/Laplace NLL (two heads mean/log-scale), learning rate 1e-4/3e-4; fixed AdamW/weight_decay/batch/epochs/patience/clip values are documented/validated in config.
  - First-layer mask zeroes current/future current-channel kernel offsets; output at a pixel depends only on causal 5×5 current-channel neighborhood and allowed previous-channel planes (G/R/B progressive availability). Sentinel future/current/later-channel mutations never change predictions/features, satisfying [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md) and [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md).
  - Quantization helpers implement signed symmetric per-tensor int16 weights/activations with exact rational scales, documented deterministic rounding/clamp and bounded accumulation semantics; integer inference matches documented hand-computable quantization cases and uses no torch/float forward calls per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md).
  - Predictor ID is `masked_cnn`; `predict`/`predict_channel` batch/stream outputs are bit-identical on random/tiny/edge images and unchanged after save→load through T-0012 with `torch.load(..., weights_only=True)` (guarded skip with explicit reason if torch/models group absent).
  - Importing deployed predictor/package works without torch; missing torch at artifact load/training raises clear error mentioning `uv sync --group models`.
  - Per-channel G/R/B `.pt` artifacts/metadata valid under `masked_cnn` per [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md); raw float checkpoints are not accepted deployment artifacts.
  - Composition-root resolution tests for predictor ID `masked_cnn` and model-bundle loading/validation through T-0012 (explicit path, models root default, missing/invalid/mismatched method/version/hash, loaded once; missing torch clear error mentioning `uv sync --group models`).
- **Static tier (`@pytest.mark.static`):**
  - `predictors/masked_cnn.py` and package/facade modules do not import torch at module import time; deployed inference contains no torch forward/float calls or I/O; training helper isolated; docstrings cite governing ADR IDs and package direction per [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- **Integration tier (`@pytest.mark.integration`):**
  - Optional tiny CPU PyTorch training smoke/extension and save→load roundtrip when `torch` is installed and models group available, skipped with explicit reason otherwise; no full grid/Kodak run. Also exercise composition-root/codec roundtrip with a tiny `masked_cnn` bundle when torch is available. Integration never uses `-n`.

## Out of scope

- Editing production code under `src/`.
- Full training pipeline/grid selection/refit/dataset handling (T-0014/T-0017).
- Testing linear/GBDT predictors, other entropy backends; CLI/benchmark matrix (T-0018/T-0019).
- Adding tests for later tickets.

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- `uv run pytest --random -m "not integration and not static"` passes.
- `uv run pytest --random -m static` passes when static checks are added.
- `uv run pytest --random -m integration -v` passes or skips torch cases with visible reason.

## Handoff

- Tests only; follow [testing standards](../standards/testing.md), use `tests.factories` for images/features/bundles, and never edit production code, configs or ADRs.
- Run Acceptance commands and report pass/fail with commands/evidence. On failure leave/isolate regression test and return the failure report format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md) with expected vs actual and ADR link; never weaken tests or add skips.
