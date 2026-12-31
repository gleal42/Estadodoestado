"""The one chance to correct a misquote, with mistakes that Gemini made in the evals."""

import pytest

from estadodoestado.llm import Answer, NoUsableAnswer
from estadodoestado.models import (
    CorrectedQuote,
    Corrections,
    Decision,
    DraftAnswer,
    DraftSummary,
    Evidence,
    Speech,
    Statement,
    Topic,
)
from estadodoestado.summary import check, correct

pytestmark = pytest.mark.usefixtures("mlflow_store")

RESULT = "Submetida à votação, foi aprovada, com os votos contra do BE e do PAN."
MARKET = "as soluções que existem para as pessoas estão ainda mais perturbadas"


def speech(speech_id: str, speaker: str, text: str) -> Speech:
    return Speech(id=speech_id, speaker=speaker, party=None, page=1, url="u", text=text)


SPEECHES = [
    speech("s1", "Presidente", f"Vamos votar a proposta 45-C. {RESULT}"),
    speech("s2", "Rui Rocha", f"Portanto, {MARKET}."),
    speech("s3", "Rui Tavares", "Soluções de mercado?!"),
]


def draft(market: str = MARKET, result: str = RESULT, speech_id: str = "s2") -> DraftAnswer:
    statement = Statement(text="Mercado", evidence=[Evidence(speech_id=speech_id, quote=market)])
    vote = Decision(subject="Proposta 45-C", evidence=Evidence(speech_id="s1", quote=result))
    topics = [Topic(title="Habitação", statements=[statement])]
    return DraftAnswer(draft=DraftSummary(topics=topics, decisions=[vote]), model="fake")


MISQUOTED = draft(MARKET.replace("para as", "para las"), RESULT.replace("e do PAN", "e o PAN"))


class Model:
    def __init__(self, *quotes: tuple[int, str]):
        self.quotes = [CorrectedQuote(number=number, quote=quote) for number, quote in quotes]
        self.asked: list[str] = []

    def __call__(self, *, user: str, **_) -> Answer[Corrections]:
        self.asked.append(user)
        return Answer(Corrections(quotes=self.quotes), "fake")


@pytest.mark.covers("PLN-002.1", "PLN-002.2")
def test_corrected_quotes_save_the_statement_and_the_vote():
    model = Model((1, MARKET), (2, RESULT))
    assert check(MISQUOTED, SPEECHES).removed == ["Mercado", "Proposta 45-C"]
    assert check(correct(MISQUOTED, SPEECHES, model), SPEECHES).removed == []
    [asked] = model.asked
    assert "[s1]" in asked and "[s2]" in asked
    assert "[s3]" not in asked, "only the speeches that the quotes name"


@pytest.mark.covers("PLN-002.1")
@pytest.mark.parametrize(
    "quotes",
    [[], [(1, "isto nunca foi dito por ninguém")], [(0, MARKET), (3, MARKET)]],
    ids=["left out", "still wrong", "unknown numbers"],
)
def test_what_is_still_misquoted_is_removed(quotes):
    corrected = correct(MISQUOTED, SPEECHES, Model(*quotes))
    assert check(corrected, SPEECHES).removed == ["Mercado", "Proposta 45-C"]


@pytest.mark.covers("PLN-002.2")
def test_a_correction_cannot_give_a_vote_the_result_of_another():
    other = "Submetida à votação, foi rejeitada, com os votos contra do PSD."
    speeches = [speech("s1", "Presidente", f"{SPEECHES[0].text} Votamos a 46-C. {other}")]
    corrected = correct(MISQUOTED, speeches, Model((1, other)))
    assert "Proposta 45-C" in check(corrected, speeches).removed


@pytest.mark.parametrize(
    "answer", [draft(), draft(speech_id="s9")], ids=["nothing is wrong", "unknown speech"]
)
def test_does_not_call_the_model_without_need(answer):
    model = Model()
    assert correct(answer, SPEECHES, model) == answer
    assert model.asked == []


def test_a_failed_correction_keeps_the_rest_of_the_draft():
    def refuse(**_):
        raise NoUsableAnswer("refusal")

    assert correct(MISQUOTED, SPEECHES, refuse) == MISQUOTED
