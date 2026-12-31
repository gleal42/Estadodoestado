import json

import httpx2
import mlflow
import openai
import pytest

from estadodoestado import llm
from estadodoestado.models import DraftSummary, Speech
from estadodoestado.summary import PROMPT_VERSION, summarise

pytestmark = pytest.mark.usefixtures("mlflow_store")

SPEECH = Speech(
    id="s1", speaker="Rui Rocha", party="IL", page=9, url="u", text="Foram construídas zero casas."
)
DRAFT = {
    "topics": [
        {
            "title": "Habitação",
            "statements": [
                {
                    "text": "Rui Rocha (IL) disse que nenhuma casa foi construída",
                    "evidence": [{"speech_id": "s1", "quote": "Foram construídas zero casas"}],
                }
            ],
        }
    ],
    "decisions": [],
}


def fake_api(
    text: str = "", finish: str = "stop", status: int = 200
) -> tuple[openai.OpenAI, list[dict]]:
    """A client whose network is replaced by one canned answer."""
    requests = []
    message = {"role": "assistant", "content": text}
    answer = {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": llm.SUMMARY_MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(status, json=answer)

    http = openai.DefaultHttpxClient(transport=httpx2.MockTransport(reply))
    return openai.OpenAI(api_key="test", http_client=http), requests


@pytest.mark.covers("PLN-002.4")
def test_call_is_traced_with_model_prompt_version_and_tokens():
    client, _ = fake_api(json.dumps(DRAFT))
    summary = summarise([SPEECH], ask=lambda **kwargs: llm.ask(client=client, **kwargs))
    assert summary.topics[0].title == "Habitação"
    assert (summary.model, summary.prompt_version) == (llm.SUMMARY_MODEL, PROMPT_VERSION)

    mlflow.flush_trace_async_logging()
    [trace] = mlflow.search_traces(
        filter_string="trace.name = 'draft_summary'", max_results=1, return_type="list"
    )
    assert trace.info.tags["prompt_version"] == PROMPT_VERSION
    usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
    assert usage.items() <= trace.info.token_usage.items()
    models = {span.get_attribute("mlflow.llm.model") for span in trace.data.spans}
    assert llm.SUMMARY_MODEL in models


def test_request_carries_the_prompt_and_the_schema():
    client, requests = fake_api(json.dumps(DRAFT))
    llm.ask(system="Resume", user="[s1] Olá", schema=DraftSummary, client=client)
    [request] = requests
    assert [m["content"] for m in request["messages"]] == ["Resume", "[s1] Olá"]
    schema = request["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == {"topics", "decisions"}


@pytest.mark.parametrize(
    ("text", "finish"),
    [
        (json.dumps(DRAFT), "length"),
        (json.dumps(DRAFT), "content_filter"),
        ('{"topics": [{"ti', "stop"),
        ("", "stop"),
    ],
)
def test_an_unfinished_answer_is_never_used(text, finish):
    client, _ = fake_api(text, finish)
    with pytest.raises(llm.NoUsableAnswer):
        llm.ask(system="s", user="u", schema=DraftSummary, client=client)


def test_token_usage_is_logged(caplog):
    client, _ = fake_api(json.dumps(DRAFT))
    llm.ask(system="s", user="u", schema=DraftSummary, client=client)
    assert f"{llm.SUMMARY_MODEL} answered: 100 tokens in, 20 out" in caplog.messages


def test_provider_is_configuration(monkeypatch):
    with pytest.raises(llm.MissingKey):
        llm._client()
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    assert (llm._client().base_url, llm._client().api_key) == (llm.GEMINI, "gemini-key")

    llm._client.cache_clear()
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1/")
    monkeypatch.setenv("LLM_API_KEY", "other-key")
    assert llm._client().base_url == "https://openrouter.ai/api/v1/"
    assert llm._client().api_key == "other-key"


def test_a_refused_call_is_logged_before_the_retry(caplog):
    replies = [httpx2.Response(503, headers={"retry-after": "0"}), httpx2.Response(200, json={})]
    http = openai.DefaultHttpxClient(
        transport=httpx2.MockTransport(lambda request: replies.pop(0)),
        event_hooks={"response": [llm.log_refusal]},
    )
    client = openai.OpenAI(api_key="test", http_client=http, max_retries=1)
    client.models.list()
    assert "answered 503 (retry after: 0)" in caplog.text
