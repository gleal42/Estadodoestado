"""How a summary is scored. Every score is between 0 and 1.

Code scores whatever code can decide. A model judges the rest: whether the key
facts are there, and whether each quote really supports its statement.
"""

import os
from collections.abc import Callable

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer
from pydantic import BaseModel

from estadodoestado import llm
from estadodoestado.models import Summary
from evals.covers import covers

# The same model as the summary's, so it can miss mistakes it makes itself. The stronger
# gemini-3.8-flash was too often overloaded on the free tier to run in CI.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL") or "gemini-3.5-flash-lite"
# Seconds. MLflow gives up after 300 by default, and the free tier can be slower than that.
JUDGE_TIMEOUT = 600
JUDGE_PROMPT = """\
You check a summary of a parliamentary debate. Judge only what is written below.

For each numbered key fact, say whether the summary states it. Different wording is fine; \
a different speaker, party or figure is not.

For each numbered statement, say whether its quotes by themselves support all of it, \
including who said it. A speaker's opinion or disputed claim that the summary presents as \
plain fact is not supported.

Give one verdict per number, with a short reason."""


class Verdict(BaseModel):
    number: int
    reason: str
    passed: bool


class Judgement(BaseModel):
    key_facts: list[Verdict]
    statements: list[Verdict]


@covers("PLN-002.1")
@scorer
def grounded(outputs) -> float:
    """Share of the draft that survived the check for verbatim quotes, after one correction."""
    summary = Summary.model_validate(outputs["summary"])
    kept = sum(len(topic.statements) for topic in summary.topics) + len(summary.decisions)
    drafted = kept + len(summary.removed)
    return kept / drafted if drafted else 0.0


@covers("PLN-002.2")
@scorer
def votes(outputs, expectations) -> float:
    """Share of votes found with the right outcome and positions. Extra votes count against."""
    summary = Summary.model_validate(outputs["summary"])
    found = [
        (d.subject, d.vote.outcome, *_positions(d.vote.model_dump())) for d in summary.decisions
    ]
    expected = expectations["votes"]
    right = sum(
        any(
            vote["proposal"] in subject and rest == [vote["outcome"], *_positions(vote)]
            for subject, *rest in found
        )
        for vote in expected
    )
    total = max(len(expected), len(found))
    return right / total if total else 1.0


def make_judge(ask: Callable = llm.ask):
    @covers("PLN-002.3")
    @scorer(name="judge", timeout=JUDGE_TIMEOUT)
    def judge(outputs, expectations) -> list[Feedback]:
        summary = Summary.model_validate(outputs["summary"])
        speakers = outputs["speakers"]
        facts = expectations["key_facts"]
        if not facts:  # a case that is only about votes
            return []
        statements = [s for topic in summary.topics for s in topic.statements]
        lines = ["Key facts:", *_numbered(facts), "", "Statements in the summary:"]
        lines += _numbered(
            s.text + "".join(f"\n   {speakers[e.speech_id]}: «{e.quote}»" for e in s.evidence)
            for s in statements
        )
        answer = ask(
            system=JUDGE_PROMPT, user="\n".join(lines), schema=Judgement, model=JUDGE_MODEL
        )
        verdicts: Judgement = answer.value
        return [
            _feedback("key_facts", verdicts.key_facts, len(facts), answer.model),
            _feedback("supported", verdicts.statements, len(statements), answer.model),
        ]

    return judge


def _feedback(name: str, verdicts: list[Verdict], expected: int, model: str) -> Feedback:
    if sorted(v.number for v in verdicts) != list(range(1, expected + 1)):
        raise ValueError(f"the judge skipped or invented items in {name}")
    failed = [f"{v.number}: {v.reason}" for v in verdicts if not v.passed]
    return Feedback(
        name=name,
        value=1 - len(failed) / expected if expected else 0.0,
        rationale="\n".join(failed) or "All passed",
        metadata={"judge": model},
    )


def _numbered(items) -> list[str]:
    return [f"{number}. {item}" for number, item in enumerate(items, start=1)]


def _positions(vote: dict) -> list[list[str]]:
    return [sorted(vote[key]) for key in ("in_favour", "against", "abstained")]
