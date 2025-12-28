from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import datetime as dt
import json


def register_model(model_uri: str, metrics: Dict[str, Any], model_name: str) -> None:
    """
    Minimal stand-in for a model registry.

    Writes/updates a simple registry JSON file under:

        MLOPS-pipeline/model_artifacts/registry.json

    This is enough to prove the 'registration' step works end-to-end
    for the project presentation.
    """
    project_root = Path(__file__).resolve().parent.parent
    artifacts_dir = project_root / "model_artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    registry_path = artifacts_dir / "registry.json"

    if registry_path.exists():
        try:
            with registry_path.open("r", encoding="utf-8") as f:
                registry = json.load(f)
        except json.JSONDecodeError:
            registry = {}
    else:
        registry = {}

    versions = registry.get(model_name, [])

    new_version = {
        "model_uri": model_uri,
        "metrics": metrics,
        "registered_at": dt.datetime.utcnow().isoformat() + "Z",
    }

    versions.append(new_version)
    registry[model_name] = versions

    with registry_path.open("w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
