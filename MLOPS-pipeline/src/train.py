from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def train_model(data_paths: Dict[str, Any]) -> str:
    """
    Training bridge for the Prefect pipeline.

    In this integrated version, we REUSE the pre-trained XGBoost model
    exported by the ML engineering part instead of retraining from scratch.

    The function returns a 'model_uri' string which, in our case,
    is simply the path to the final model JSON file under model_artifacts/.
    """
    # project_root = .../MLOPS-pipeline
    project_root = Path(__file__).resolve().parent.parent

    # artifacts_dir = .../MLOPS-pipeline/model_artifacts
    artifacts_dir = project_root / "model_artifacts"
    model_path = artifacts_dir / "final_low_vs_rest_xgb.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Expected model artifact not found at:\n  {model_path}\n\n"
            "Make sure final_low_vs_rest_xgb.json is placed under "
            "MLOPS-pipeline/model_artifacts/."
        )

    # For a real MLflow setup, we could log & return an MLflow URI.
    # For this integrated demo, we treat the file path as the 'model_uri'.
    return str(model_path)
