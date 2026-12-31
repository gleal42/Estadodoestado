"""The only module that talks to a model provider.

One function: send a prompt, get back an object that matches a schema. It uses the
OpenAI-compatible API that most providers offer, so changing provider is configuration:

    LLM_BASE_URL    default: Google's Gemini API
    LLM_API_KEY     default: the value of GEMINI_API_KEY
    SUMMARY_MODEL   default: gemini-3.5-flash-lite

For OpenRouter, LLM_BASE_URL is https://openrouter.ai/api/v1. MLflow traces the calls:
see tracing.py.

Feature: PLN-002
"""

import logging
import os
from dataclasses import dataclass
from functools import cache

import openai
from pydantic import BaseModel, ValidationError

GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"

# The free tier counts requests per model and per day, and allows more on Flash-Lite.
SUMMARY_MODEL = os.environ.get("SUMMARY_MODEL") or "gemini-3.5-flash-lite"

log = logging.getLogger(__name__)


class MissingKey(Exception):
    """No API key is configured."""


class NoUsableAnswer(Exception):
    """The model refused, ran out of room or didn't follow the schema."""


@dataclass
class Answer[T: BaseModel]:
    value: T
    model: str


@cache
def _client() -> openai.OpenAI:
    key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise MissingKey("set GEMINI_API_KEY; get one at https://aistudio.google.com/apikey")
    url = os.environ.get("LLM_BASE_URL") or GEMINI
    http = openai.DefaultHttpxClient(event_hooks={"response": [log_refusal]})
    return openai.OpenAI(api_key=key, base_url=url, timeout=600, max_retries=5, http_client=http)


def log_refusal(response) -> None:
    """Show the errors that the SDK retries, which otherwise only look like a slow model."""
    if response.is_error:
        wait = response.headers.get("retry-after", "not given")
        log.warning("The model API answered %d (retry after: %s)", response.status_code, wait)


def ask[T: BaseModel](
    *,
    system: str,
    user: str,
    schema: type[T],
    model: str = SUMMARY_MODEL,
    client: openai.OpenAI | None = None,
) -> Answer[T]:
    try:
        response = (client or _client()).chat.completions.parse(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=schema,
        )
    except (
        openai.LengthFinishReasonError,
        openai.ContentFilterFinishReasonError,
        ValidationError,
    ) as error:
        raise NoUsableAnswer(f"{model}: {error}") from error

    if usage := response.usage:
        log.info(
            "%s answered: %d tokens in, %d out",
            response.model,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
    [choice] = response.choices
    if choice.finish_reason != "stop" or choice.message.parsed is None:
        raise NoUsableAnswer(f"{model} stopped with {choice.finish_reason}")
    return Answer(value=choice.message.parsed, model=response.model)
