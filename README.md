dataset source: <https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite>

## Project layout

```text
src/jpg_compress/
├── cli/          # parser, file workflows, benchmark orchestration and composition root
├── codecs/       # external benchmark adapters, custom adapter and codec loop
├── predictors/   # predictor protocol, registry, shared features and LOCO-I/MED
├── entropy/      # facade, mappers, context model and entropy backends
├── format/       # versioned .mjc container validation and serialization
├── utils/        # image I/O, causal pixel helpers, fixed-point and process helpers
├── contracts.py  # wire-contract enums and strict edge schemas
└── models.py     # model artifact metadata helpers
```

## Usage

```bash
# Run the codec benchmark matrix on the dataset
uv run jpg-compress benchmark dataset/ --out results/benchmark_results.csv

# Compress / decompress a lossless PPM or PNG image with the custom codec
uv run jpg-compress compress input.png -o output.mjc --predictor loco_i --entropy golomb_rice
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

Architecture decision records live in [`docs/adr/`](docs/adr/README.md);
normative wire formats, schemas and formulas live in
[`docs/specs/`](docs/specs/README.md); documentation and coding conventions live
in [`docs/standards/`](docs/standards/README.md).
