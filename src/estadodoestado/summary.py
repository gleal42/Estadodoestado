"""Draft a summary with a model, let it correct its misquotes once, then check it with code.

Feature: PLN-002
"""

import hashlib
import logging
from collections.abc import Callable
from importlib.resources import files

import mlflow

from estadodoestado import grounding, llm
from estadodoestado.models import Corrections, DraftAnswer, DraftSummary, Speech, Summary

PROMPTS = files("estadodoestado").joinpath("prompts")
PROMPT = PROMPTS.joinpath("plenary_summary.md").read_text("utf-8")
CORRECTION_PROMPT = PROMPTS.joinpath("correct_quotes.md").read_text("utf-8")
PROMPT_VERSION = hashlib.sha256((PROMPT + CORRECTION_PROMPT).encode()).hexdigest()[:12]

Ask = Callable[..., llm.Answer]

log = logging.getLogger(__name__)


@mlflow.trace(name="draft_summary")
def draft(speeches: list[Speech], ask: Ask = llm.ask) -> DraftAnswer:
    mlflow.update_current_trace(tags={"prompt_version": PROMPT_VERSION, "feature": "PLN-002"})
    log.info("Asking the model to summarise %d speeches", len(speeches))
    answer = ask(system=PROMPT, user=render(speeches), schema=DraftSummary)
    return DraftAnswer(draft=answer.value, model=answer.model)


@mlflow.trace(name="correct_quotes")
def correct(answer: DraftAnswer, speeches: list[Speech], ask: Ask = llm.ask) -> DraftAnswer:
    """Ask once for the right wording of quotes that don't match. The check still decides.

    Only the quotes can change, not the statements. The model sees just the speeches that
    the quotes name, because a short text is easier to copy from than a whole session.
    """
    mlflow.update_current_trace(tags={"prompt_version": PROMPT_VERSION, "feature": "PLN-002"})
    draft = answer.draft.model_copy(deep=True)
    wrong = grounding.misquotes(draft, speeches)
    if not wrong:
        return answer

    log.info("Asking the model to correct %d quotes", len(wrong))
    items = "\n\n".join(
        f"{number}. Claim: {text}\nSpeech: {evidence.speech_id}\nQuote: {evidence.quote}"
        for number, (text, evidence) in enumerate(wrong, start=1)
    )
    named = {evidence.speech_id for _, evidence in wrong}
    transcript = render([speech for speech in speeches if speech.id in named])
    try:
        reply = ask(
            system=CORRECTION_PROMPT,
            user=f"Items:\n\n{items}\n\nSpeeches:\n\n{transcript}",
            schema=Corrections,
        )
    except llm.NoUsableAnswer as error:
        # The rest of the draft is still good.
        log.warning("No corrections: %s", error)
        return answer
    for correction in reply.value.quotes:
        if 1 <= correction.number <= len(wrong):
            wrong[correction.number - 1][1].quote = correction.quote
    return answer.model_copy(update={"draft": draft})


@mlflow.trace(name="check_summary")
def check(answer: DraftAnswer, speeches: list[Speech]) -> Summary:
    summary = grounding.verify(answer.draft, speeches)
    for text in summary.removed:
        log.warning("Removed for lack of evidence: %s", text)
    kept = sum(len(topic.statements) for topic in summary.topics)
    log.info(
        "Kept %d statements and %d votes, removed %d",
        kept,
        len(summary.decisions),
        len(summary.removed),
    )
    return summary.model_copy(update={"model": answer.model, "prompt_version": PROMPT_VERSION})


def summarise(speeches: list[Speech], ask: Ask = llm.ask) -> Summary:
    """All steps in one go, for the evals. The Temporal workflow runs them separately."""
    return check(correct(draft(speeches, ask), speeches, ask), speeches)


def render(speeches: list[Speech]) -> str:
    def label(speech: Speech) -> str:
        return f"{speech.speaker} ({speech.party})" if speech.party else speech.speaker

    return "\n\n".join(f"[{s.id}] {label(s)}\n{s.text}" for s in speeches)
