import mlflow
import pytest

from estadodoestado import llm, tracing


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    """Tests must never reach a real model, even on a machine that has a key."""
    for name in ("GEMINI_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    llm._client.cache_clear()


@pytest.fixture(scope="session")
def mlflow_store(tmp_path_factory):
    """A throwaway MLflow database, so test runs don't mix with real ones."""
    with pytest.MonkeyPatch.context() as patch:
        path = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
        patch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{path}")
        tracing.start("tests")
        yield
        mlflow.openai.autolog(disable=True)
