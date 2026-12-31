# Testing standards

Conventions for the codec test suite. They keep it fast, deterministic, honest
about bit-exactness, and consistent across tiers. Follow them when adding or
changing tests.

## Tiers

| Tier        | Location                     | Requirements                                                                                                   | Speed           |
| ----------- | ---------------------------- | -------------------------------------------------------------------------------------------------------------- | --------------- |
| Unit        | `tests/unit/`                | None — mirrors `src/jpg_compress/`, external I/O and tools mocked/faked                                           | Fast (seconds)  |
| Static      | `tests/static/`              | None — AST/inventory scans of the source tree and project files                                                 | Instant         |
| Integration | `tests/integration/<area>/`  | Real external tools (`ffmpeg`, `cjpeg`, `optipng`), real Kodak `dataset/`, CLI roundtrips, tiny/trained model bundles, PyTorch training smoke, benchmarks | Slow (minutes)  |

Rule of thumb:

- **Unit** — exercise one pure function, predictor, mapper, context model,
  entropy backend, container helper, or adapter with fakes and no external
  process/dataset/model.
- **Static** — enforce an architectural, layout or inventory rule by scanning
  source files, at no runtime cost.
- **Integration** — prove the wiring and numeric contract against real tools,
  real Kodak images, real CLI runs, real model bundles, or training smoke runs.

Mocked external-process tests are unit tests, not integration tests. Only
real-tool/dataset/model/CLI end-to-end tests belong under
`tests/integration/`.

## Markers

- Register `static` and `integration` in `pyproject.toml` under
  `[tool.pytest.ini_options].markers`; `--strict-markers` and `--random` are
  already enabled via `addopts`. A typo fails loudly.
- Every test in `tests/static/` carries `@pytest.mark.static`; every test in
  `tests/integration/` carries `@pytest.mark.integration`.
- **Collection guards in each tier's `conftest.py` fail the run** if a test is
  missing its marker (or carries the wrong tier marker), so a mis-placed test
  cannot silently slip into another tier:
  - `tests/static/conftest.py` fails unmarked tests and non-`static` markers;
  - `tests/integration/conftest.py` fails unmarked tests and non-`integration`
    markers;
  - `tests/unit/conftest.py` fails tests carrying `static` or `integration`
    markers.
- **Unit tests are unmarked** — "unit" simply means not static and not
  integration.
- Optional dependencies and assets use `pytest.mark.skipif` with an explicit
  `reason`:
  - missing external tool (`ffmpeg`, `cjpeg`, `optipng`),
  - missing real dataset (`dataset/` Kodak images),
  - missing optional `models` group / `torch` (`models/` bundles or CNN smoke).

  ```python
  @pytest.mark.skipif(shutil.which("cjpeg") is None, reason="cjpeg not installed")
  @pytest.mark.integration
  def test_jpeg_baseline_matches_reference() -> None: ...
  ```

  Never skip silently with an `if`, and never import `torch` at test-module
  import time without a guarded skip or lazy import inside the test.

## Where tests live

- **Unit** files mirror the source module tree under `tests/unit/`: a test for
  `src/jpg_compress/entropy/rans.py` lives at
  `tests/unit/entropy/test_rans.py`.
- **Static** files are organised by boundary/inventory rule, not by source
  module (for example package-direction scan, print/I/O boundary scan, ADR
  citation inventory).
- **Integration** files live under `tests/integration/<area>/`, for example
  `tests/integration/codecs/`, `tests/integration/format/`,
  `tests/integration/predictors/`, `tests/integration/entropy/`,
  `tests/integration/cli/`, `tests/integration/benchmark/`.
- File names are `test_<something>.py`; test functions are
  `test_<behaviour>`. Files that require a real tool/dataset/model group keep
  the dependency guard visible at the top of the file.
- Integration tests are **never parallelized**: do not pass `-n` (including
  `-n auto`) to any run that includes integration tests, because they share
  external tool state, model artifacts and benchmark temp paths. `-n auto` is
  acceptable only for the unit tier.

## Fixtures and factories

Build test data with shared **factories** under the `tests/factories` package,
never by hand-copying arrays or headers in each test. Import factories from the
package facade (`tests.factories`), never from deep module paths, so the internal
layout can evolve. Factories are plain deterministic Python builders; no
polyfactory dependency is used.

The facade provides builders for:

- **Seeded image and residual builders** — small color/grayscale images and
  signed residual streams with explicit shape, seed and channel order, matching
  the deterministic protocol (`seed = 42` where the decision protocol requires
  it; tests may pass another seed when testing seed handling).
- **Causal buffers** — buffers with known reconstructed history and sentinel
  values in current/future positions so tests can fail on future-pixel or
  later-channel reads per
  [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md).
- **Container headers** — valid `.mjc` headers/metadata with overridable
  fields (magic, version, dimensions, component IDs, model reference, payload
  length, CRC32) and matching raw container bytes for corruption tests per
  [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md).
- **Metadata/model bundles** — tiny valid bundle metadata, hashes and fake or
  tiny trained channel artifacts in the per-channel layout per
  [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) and
  [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md);
  checksum/version-mismatch variants fail with explicit errors.
- **Temporary PPM files** — deterministic PPM/PNG inputs under `tmp_path` for
  CLI and external-tool integration tests without committed image fixtures.

Factories derive related fields from one source of truth (for example CRC and
payload length from payload bytes, channel artifact hashes from bytes) so a
freshly built object is never internally inconsistent. Put a helper shared by
several factories in one shared helpers module; keep a single-factory helper
private to its module. Do not duplicate helpers.

## Test quality and anti-patterns

- **One behaviour asserted once per tier.** Before adding a test, check whether
  the branch is already covered; if deleting the test would leave no branch
  uncovered, do not add it.
- **Test our code, not NumPy/scikit-learn/PyTorch.** A test that can only fail
  because a third-party library changed is not ours; pin our wiring,
  quantization, rounding/clamping, causality and error branches instead.
- **Parametrization.** Prefer one parametrized test over several near-identical
  functions. Always pass explicit `ids=`. Split passing and failing cases into
  separate tests: all-success cases end in `_passes`, all-rejection cases end
  in `_fails`. A test name describes a single expected outcome. When cases
  differ in the expected result, parametrize the oracle too; do not branch on
  different expected outcomes inside the test body. Do not parametrize when
  cases need different fixtures/mock setups or share no assertion logic.
- **Arrange–Act–Assert**, phases separated by blank lines, no phase comments.
- **Precise assertions.** Expected value on the right; compare bytes/arrays
  exactly where the contract is bit-exact; use `pytest.approx` for intentional
  floats; use `match=` on `pytest.raises`; prefer exact values over truthiness.
- **Mocking with `mocker`.** Patch at the module attribute path where it is
  used, not where it is defined; set return values/side effects explicitly;
  assert interactions on our call sites. Use small reusable mock builders as
  helpers.
- **Order-independent.** `--random` reorders the suite; a test depending on
  another test's state is a bug.
- **No sleeps, prints or debug leftovers.** Never wait with `time.sleep` for a
  side effect; call the real condition or tool synchronously. No `print`,
  `breakpoint`, or commented-out assertions.
- **Skips only via `skipif` with a visible `reason`**, never a silent `if`.
  A flaky test is fixed, not retried or skipped.
- **Comments only the crucial.** No module docstrings restating the file, no
  banners or step numbers. A test-function docstring is optional — add one only
  when the name does not already say what is verified.
- **Determinism and bit-exactness.** Cover encoder/decoder traversal parity,
  save/load prediction equality, future-access rejection, container/checksum
  validation and model bundle validation where the governing ADR requires them
  ([C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md),
  [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)).

## Running tests

Commands run from the repository root with `uv`:

```bash
# unit (unmarked tests)
uv run pytest --random -m "not integration and not static"

# static AST/inventory scans
uv run pytest --random -m static

# integration (real tools/dataset/CLI/models; never parallelized)
uv run pytest --random -m integration -v

# everything
uv run pytest --random

# format, lint and types
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests

# optional coverage
uv run pytest --random --cov=jpg_compress --cov-report=term-missing
```

## CI behaviour

- The **fast required CI job** uses default dependencies (`uv sync --frozen`)
  and runs `ruff format --check .`, `ruff check .`, `mypy src tests`, static
  scans and unit tests. Coverage is optional and may run in this job.
- Integration tests are an **optional/manual job** (for example
  `workflow_dispatch` or a dedicated job) because they need real external tools
  and the Kodak dataset; they run with `-m integration -v` and never with
  `-n`.
- **Never put the `models` dependency group or PyTorch in default CI.** PyTorch
  training smoke and model-bundle integration tests are skipped with an
  explicit reason when `torch`/`models/` are absent; they run only in an
  explicitly configured optional environment (`uv sync --group models`).
- Tier collection guards keep CI fast and deterministic: a test placed in the
  wrong tier fails collection rather than silently running where it does not
  belong.

## Adding a test — checklist

01. **Pick the tier** — real tool/dataset/CLI/model/training smoke → integration;
    a source/import/layout rule → static; otherwise unit.
02. **Place it** — mirror the source module tree, add the static rule area, or
    add to the relevant `tests/integration/<area>/`.
03. **Add the marker** if it is static or integration; unit tests stay
    unmarked. Add `skipif(..., reason=...)` for optional tool/dataset/torch.
04. **Use shared fixtures/factories**; do not hand-build duplicated images,
    residual streams, causal buffers, headers or model bundles.
05. **Mock external calls** in unit tests with `mocker` at the use site.
06. **Assert real behaviour** — causality, bit-exactness, validation errors,
    numeric path — with a docstring only if needed.
07. **Parametrize** repeated cases with explicit `ids=`, split into
    `_passes`/`_fails`, and avoid branching on expected outcomes.
08. **Check for duplication** across tiers and that the test pins our code,
    not a library.
09. **Run it**, then confirm the suite is green:

    ```bash
    uv run ruff format --check . && uv run ruff check .
    uv run mypy src tests
    uv run pytest --random -m static
    uv run pytest --random -m "not integration and not static"
    # plus, when touching tools/dataset/CLI/models:
    uv run pytest --random -m integration -v
    ```

## Test-ticket bug-loop rule

When working from a test ticket, the **testing subagent writes tests only**.
It must not edit production code to make tests pass, weaken assertions, add
skips, or mark failures as expected. If a test reveals a bug or contract
mismatch, report the failing scenario, command, expected vs actual behaviour and
relevant ADR link to the **implementation subagent**, and leave the regression
test in place (or isolated as a reported failure) for the implementation change.
