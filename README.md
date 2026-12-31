dataset source: <https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite>

## Project layout

```text
src/jpg_compress/
├── cli/          # command-line entry point and argument parsing
├── benchmark/    # benchmark orchestration and CSV summary
├── codecs/       # external benchmark adapters and custom codec adapter
├── predictors/   # pixel predictor interfaces and implementations
├── entropy/      # entropy coder interfaces and implementations
├── format/       # versioned .mjc container format
└── utils/        # image conversion and external process helpers
```

## Usage

```bash
# Run the baseline benchmark
uv run jpg-compress benchmark dataset/ --out results/benchmark_results.csv

# Compress / decompress with the custom codec (API scaffolded)
uv run jpg-compress compress input.png -o output.mjc
uv run jpg-compress decompress output.mjc -o restored.png
```

## Development

```bash
uv sync                                   # install runtime and dev dependencies
uv sync --group models                    # also install PyTorch (ROCm wheel on Linux)
uv run ruff format .                      # format code
uv run ruff check .                       # lint code
uv run mypy src tests                     # type check
uv run pytest                             # run tests
uv run pytest --cov=jpg_compress          # run tests with coverage
```

CI runs formatting, linting, type checking, and tests on every push and pull request.

## Documentation

Architecture decision records live in [`docs/adr/`](docs/adr/README.md).
