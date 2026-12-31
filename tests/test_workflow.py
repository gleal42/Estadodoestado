"""Run the real workflow and activities on Temporal's test server.

Only the parliament site and the model are fake. The test server skips the waits between
retries. It is downloaded on first use, unless TEMPORAL_TEST_SERVER names a copy.
"""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
import mlflow
import pytest
from temporalio.client import WorkflowFailureError
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.testing import WorkflowEnvironment

from estadodoestado.activities import Activities
from estadodoestado.llm import Answer, NoUsableAnswer
from estadodoestado.models import (
    CorrectedQuote,
    Corrections,
    DraftSummary,
    Evidence,
    SessionRef,
    Statement,
    Topic,
)
from estadodoestado.store import Store
from estadodoestado.worker import workers
from estadodoestado.workflow import TASK_QUEUE, PlenarySummaryWorkflow

pytestmark = pytest.mark.usefixtures("mlflow_store")

REF = SessionRef.parse("17/02/021/2026-11-24")
QUOTE = "O Orçamento reduz impostos"


class Site:
    """Three transcript pages. `failures` maps a page to the statuses it gives first."""

    def __init__(self, failures: dict[int, list[int]] | None = None):
        self.failures = failures or {}
        self.requests: list[int] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        number = int(request.url.path.rsplit("/", 1)[1])
        self.requests.append(number)
        if self.failures.get(number):
            return httpx.Response(self.failures[number].pop(0))
        return httpx.Response(
            200,
            text=f"""<div id="pageTextRaw"><p>O Sr. Paulo Núncio (CDS-PP): — {QUOTE}.</p></div>
            <ul class="pagination"><li><a href="{REF.page_url(3)}">3</a></li></ul>""",
        )


class Model:
    """Drafts a good and a misquoted statement. `correction` is its second try at the quote."""

    def __init__(self, *errors: Exception, correction: str = "O Orçamento é péssimo"):
        self.errors = list(errors)
        self.correction = correction
        self.calls = 0
        self.corrections = 0

    def __call__(self, *, schema: type, **_) -> Answer:
        if schema is Corrections:
            self.corrections += 1
            quote = CorrectedQuote(number=1, quote=self.correction)
            return Answer(value=Corrections(quotes=[quote]), model="fake")
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        good = Statement(text="Boa", evidence=[Evidence(speech_id="s1", quote=QUOTE)])
        bad = Statement(text="Má", evidence=[Evidence(speech_id="s1", quote="O Orçamento é mau")])
        draft = DraftSummary(topics=[Topic(title="OE", statements=[good, bad])], decisions=[])
        return Answer(value=draft, model="fake")


@pytest.fixture
async def temporal():
    async with await WorkflowEnvironment.start_time_skipping(
        data_converter=pydantic_data_converter,
        test_server_existing_path=os.environ.get("TEMPORAL_TEST_SERVER"),
    ) as env:
        yield env.client


async def run(client, store: Store, site: Site, model: Model, summarise: bool = True) -> str:
    with (
        ThreadPoolExecutor(5) as pool,
        httpx.Client(transport=httpx.MockTransport(site)) as http,
    ):
        main, downloads = workers(client, Activities(store, http, model, pause=0), pool)
        async with main, downloads:
            return await client.execute_workflow(
                PlenarySummaryWorkflow.run,
                args=[REF, summarise],
                id=str(uuid.uuid4()),
                task_queue=TASK_QUEUE,
            )


@pytest.mark.covers("PLN-001.2", "PLN-002.1")
async def test_retries_downloads_then_saves_only_supported_statements(temporal, tmp_path):
    site, store = Site(failures={2: [503, 500]}), Store(tmp_path)
    path = await run(temporal, store, site, Model())
    assert site.requests == [1, 2, 2, 2, 3]
    saved = (tmp_path / REF.key / "summary.json").read_text("utf-8")
    assert path.endswith("summary.json")
    assert '"text": "Boa"' in saved
    assert '"removed": [\n    "Má"\n  ]' in saved


@pytest.mark.covers("PLN-002.1")
async def test_a_corrected_quote_saves_its_statement(temporal, tmp_path):
    model = Model(correction=QUOTE)
    await run(temporal, Store(tmp_path), Site(), model)
    saved = (tmp_path / REF.key / "summary.json").read_text("utf-8")
    assert '"text": "Má"' in saved
    assert '"removed": []' in saved
    assert (model.calls, model.corrections) == (1, 1)


@pytest.mark.covers("PLN-001.2")
async def test_a_second_run_downloads_only_what_is_missing(temporal, tmp_path):
    site, store = Site(failures={3: [403]}), Store(tmp_path)
    with pytest.raises(WorkflowFailureError):
        await run(temporal, store, site, Model())
    assert site.requests == [1, 2, 3], "when the site refuses, stop asking"

    await run(temporal, store, site, Model())
    assert site.requests == [1, 2, 3, 3]


@pytest.mark.covers("PLN-001.1")
def test_downloads_are_two_seconds_apart(tmp_path, monkeypatch):
    pauses = []
    monkeypatch.setattr("estadodoestado.activities.time.sleep", pauses.append)
    site = Site(failures={2: [503]})
    with httpx.Client(transport=httpx.MockTransport(site)) as http:
        activities = Activities(Store(tmp_path), http)
        activities.download_page(REF, 1)
        with pytest.raises(httpx.HTTPStatusError):
            activities.download_page(REF, 2)
        activities.download_page(REF, 1)
    assert pauses == [2, 2], "after each request, also a failed one, but not for a saved page"


async def test_download_only_does_not_call_the_model(temporal, tmp_path):
    model = Model()
    assert await run(temporal, Store(tmp_path), Site(), model, summarise=False) == ""
    assert model.calls == 0


async def test_waits_when_the_free_limit_is_used_up(temporal, tmp_path):
    model = Model(*[RuntimeError("daily limit")] * 6)
    assert await run(temporal, Store(tmp_path), Site(), model)
    assert model.calls == 7, "the test server skips the hours in between"


async def test_does_not_retry_an_answer_that_would_repeat(temporal, tmp_path):
    model = Model(NoUsableAnswer("refusal"))
    with pytest.raises(WorkflowFailureError):
        await run(temporal, Store(tmp_path), Site(), model)
    assert model.calls == 1


@pytest.mark.covers("PLN-002.4")
async def test_the_steps_are_grouped_by_session_in_mlflow(temporal, tmp_path):
    before = {trace.info.trace_id for trace in _traces_of_session()}
    await run(temporal, Store(tmp_path), Site(), Model())
    new = [trace for trace in _traces_of_session() if trace.info.trace_id not in before]
    names = sorted(trace.data.spans[0].name for trace in new)
    assert names == ["check_summary", "correct_quotes", "draft_summary"]


def _traces_of_session() -> list:
    mlflow.flush_trace_async_logging()
    return mlflow.search_traces(
        filter_string=f"metadata.`mlflow.trace.session` = '{REF.key}'", return_type="list"
    )


async def test_each_step_is_logged(temporal, tmp_path, caplog):
    path = await run(temporal, Store(tmp_path), Site(), Model())
    said = [r.getMessage() for r in caplog.records if r.name.startswith("estadodoestado.")]
    assert said == [
        f"{REF.key}: saved page 1 of 3",
        f"{REF.key}: 2 of 3 pages still to download",
        f"{REF.key}: saved page 2 of 3",
        f"{REF.key}: saved page 3 of 3",
        f"{REF.key}: split into 3 speeches",
        "Asking the model to summarise 3 speeches",
        "Asking the model to correct 1 quotes",
        "Removed for lack of evidence: Má",
        "Kept 1 statements and 0 votes, removed 1",
        f"{REF.key}: summary saved in {path}",
    ]
