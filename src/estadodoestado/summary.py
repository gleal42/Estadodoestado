"""Draft a summary with a model, then check it with code.

Feature: PLN-002
"""

import hashlib
from collections.abc import Callable
from importlib.resources import files

import mlflow

from estadodoestado import grounding, llm
from estadodoestado.models import DraftAnswer, DraftSummary, Speech, Summary

PROMPT = files("estadodoestado").joinpath("prompts/plenary_summary.md").read_text("utf-8")
PROMPT_VERSION = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]

Ask = Callable[..., llm.Answer[DraftSummary]]


@mlflow.trace(name="draft_summary")
def draft(speeches: list[Speech], ask: Ask = llm.ask) -> DraftAnswer:
    mlflow.update_current_trace(tags={"prompt_version": PROMPT_VERSION, "feature": "PLN-002"})
    answer = ask(system=PROMPT, user=render(speeches), schema=DraftSummary)
    return DraftAnswer(draft=answer.value, model=answer.model)


@mlflow.trace(name="check_summary")
def check(answer: DraftAnswer, speeches: list[Speech]) -> Summary:
    summary = grounding.verify(answer.draft, speeches)
    return summary.model_copy(update={"model": answer.model, "prompt_version": PROMPT_VERSION})


def summarise(speeches: list[Speech], ask: Ask = llm.ask) -> Summary:
    """Both steps in one go, for the evals. The Temporal workflow runs them separately."""
    return check(draft(speeches, ask), speeches)


def render(speeches: list[Speech]) -> str:
    def label(speech: Speech) -> str:
        return f"{speech.speaker} ({speech.party})" if speech.party else speech.speaker

    return "\n\n".join(f"[{s.id}] {label(s)}\n{s.text}" for s in speeches)
