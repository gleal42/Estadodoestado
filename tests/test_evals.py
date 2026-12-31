"""Check the evals themselves, with a fake model: good answers pass and bad ones don't."""

import re

import pytest

from estadodoestado.llm import Answer
from estadodoestado.models import Corrections, Decision, DraftSummary, Evidence, Statement, Topic
from evals.plenary_summary.run import CASES, evaluate, load_case, read_speeches
from evals.plenary_summary.scorers import Judgement, Verdict

pytestmark = pytest.mark.usefixtures("mlflow_store")


class Model:
    """Answers as summariser and as judge, with one kind of mistake if asked."""

    def __init__(self, mistake: str = ""):
        self.mistake = mistake

    def __call__(self, *, user: str, schema: type, **_) -> Answer:
        if schema is Judgement:
            if self.mistake == "judge crash":
                raise RuntimeError("judge down")
            if self.mistake in ("judge skips once", "judge skips"):
                if self.mistake == "judge skips once":
                    self.mistake = ""
                return Answer(Judgement(key_facts=[], statements=[]), "judge")
            facts, statements = user.split("Statements in the summary")
            return Answer(
                Judgement(
                    key_facts=self.judge(facts, "missing fact"),
                    statements=self.judge(statements, "unsupported"),
                ),
                "judge",
            )
        if schema is Corrections:
            return Answer(Corrections(quotes=[]), "fake")
        if self.mistake == "crash":
            raise RuntimeError("network down")
        return Answer(self.summarise(user), "fake")

    def judge(self, items: str, mistake: str) -> list[Verdict]:
        numbers = re.findall(r"^(\d+)\. ", items, re.M)
        return [Verdict(number=n, reason="", passed=self.mistake != mistake) for n in numbers]

    def summarise(self, transcript: str) -> DraftSummary:
        speech_id = transcript[1 : transcript.index("]")]
        quote = transcript.split("\n")[1][:60]
        if self.mistake == "invented quote":
            quote = "Isto nunca foi dito por ninguém"
        statement = Statement(text="x", evidence=[Evidence(speech_id=speech_id, quote=quote)])
        votes = re.findall(
            r"(?:proposta|Proposta de Lei n\.º) (\S+)[^:]*?(Submetida à votação, .*?\.)(?= |\n|$)",
            transcript,
        )
        if self.mistake == "missed vote":
            votes = votes[1:]
        return DraftSummary(
            topics=[Topic(title="t", statements=[statement])],
            decisions=[
                Decision(
                    subject=f"Proposta {proposal}",
                    evidence=Evidence(speech_id=speech_id, quote=result),
                )
                for proposal, result in votes
            ],
        )


def test_good_answers_pass():
    outcome = evaluate(Model())
    assert (outcome.problems, outcome.notes) == ([], [])
    assert outcome.means == {"grounded": 1, "votes": 1, "key_facts": 1, "supported": 1}


@pytest.mark.parametrize(
    ("mistake", "problem"),
    [
        ("invented quote", "grounded is"),
        ("missed vote", "votes is"),
        ("missing fact", "key_facts is"),
        ("unsupported", "supported is"),
        ("crash", "no summary, RuntimeError('network down')"),
        ("judge skips", "no score for key_facts, key_facts has 5 items, but the judge gave []"),
        ("judge crash", "no score for supported, judge down"),
    ],
)
def test_each_kind_of_mistake_fails(mistake, problem):
    problems = evaluate(Model(mistake)).problems
    assert any(problem in p for p in problems), problems


def test_the_judge_is_asked_again_when_it_skips_items():
    assert evaluate(Model("judge skips once")).problems == []


def test_a_failed_statement_is_shown_with_its_quote():
    notes = evaluate(Model("unsupported")).notes
    assert any("1. x\n   " in note and "«" in note and "❌" in note for note in notes), notes


@pytest.mark.parametrize("path", sorted(CASES.glob("*.toml")), ids=lambda path: path.stem)
def test_case_is_a_short_excerpt_with_a_source(path):
    case = load_case(path.stem)
    assert case["source"].startswith("https://debates.parlamento.pt/")
    assert len(case["excerpt"]) < 2500, "whole transcripts don't belong in the repository"
    assert read_speeches(case)
