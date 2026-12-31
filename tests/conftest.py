import logging

import mlflow
import pytest

from estadodoestado import llm, tracing

log = logging.getLogger("tests")


def pytest_runtest_logstart(nodeid):
    """Mark in test.log where each test starts. Errors before PASSED were part of the test."""
    log.info("===== %s", nodeid)


def pytest_runtest_logreport(report):
    if report.when == "call" or report.failed:
        log.info("===== %s %s", report.outcome.upper(), report.nodeid)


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
