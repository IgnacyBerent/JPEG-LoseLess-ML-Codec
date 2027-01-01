"""Model artifact metadata persistence (C-ADR-0006)."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ModelMetadata:
    predictor: str
    version: int = 1
    dataset: list[str] = field(default_factory=list)
    seed: int | None = None
    hyperparameters: dict[str, object] = field(default_factory=dict)


def save_metadata(path: Path, metadata: ModelMetadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")


def load_metadata(path: Path) -> ModelMetadata:
    data = json.loads(path.read_text(encoding="utf-8"))
    return ModelMetadata(**data)
