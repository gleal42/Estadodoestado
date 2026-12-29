"""Where MLflow keeps its records, and what it records by itself.

Feature: PLN-002
"""

import os

import mlflow


def start(experiment: str) -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)
    # Records the prompt, answer, model and token usage of every model call.
    mlflow.openai.autolog()
