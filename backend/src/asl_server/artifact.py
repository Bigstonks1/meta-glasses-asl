"""Load a model artifact directory (see AGENTS.md "Model artifact")."""

import json
from dataclasses import dataclass
from pathlib import Path

from asl_server.schemas import Gloss, ModelInfo


@dataclass(frozen=True)
class ModelArtifact:
    path: Path
    config: dict
    labels: list[Gloss]
    info: ModelInfo

    @property
    def weights_file(self) -> Path | None:
        for name in ("model.pt", "model.onnx"):
            if (self.path / name).is_file():
                return self.path / name
        return None


def load_artifact(model_dir: str | Path) -> ModelArtifact:
    path = Path(model_dir)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config.get("comparison_only"):
        raise ValueError(f"{path}: comparison-only model (AGENTS.md), not for serving")
    labels = [Gloss(**g) for g in json.loads((path / "labels.json").read_text(encoding="utf-8"))]
    if [g.id for g in labels] != list(range(len(labels))):
        raise ValueError(f"{path / 'labels.json'}: ids must be 0..N-1 in order")
    info = ModelInfo(
        model_id=config["model_id"],
        architecture=config["architecture"],
        num_classes=len(labels),
        num_frames=config["num_frames"],
        keypoint_set=config["keypoint_set"],
        confidence_threshold=config["confidence_threshold"],
        trained_at=config.get("trained_at"),
    )
    return ModelArtifact(path=path, config=config, labels=labels, info=info)
