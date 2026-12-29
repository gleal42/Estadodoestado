import pytest

from estadodoestado.grounding import read_vote, verify
from estadodoestado.models import Decision, DraftSummary, Evidence, Speech, Statement, Topic

RESULT = (
    "Submetida à votação, foi rejeitada, com os votos contra do PSD, da IL e do CDS-PP, "
    "os votos a favor do PS, do L, do PCP, do BE, do PAN e do JPP e a abstenção do CH."
)
SPEECHES = [
    Speech(
        id="s1",
        speaker="Presidente",
        party=None,
        page=31,
        url="u",
        text=f"Vamos votar a proposta 2025-C, do PS. {RESULT}",
    ),
    Speech(
        id="s2",
        speaker="Rui Rocha",
        party="IL",
        page=32,
        url="u",
        text="O número de «camas» que existia era exatamente igual ao de 2018.",
    ),
]


def draft(*evidence: Evidence) -> DraftSummary:
    statement = Statement(text="As camas não aumentaram", evidence=list(evidence))
    return DraftSummary(topics=[Topic(title="Habitação", statements=[statement])], decisions=[])


@pytest.mark.covers("PLN-002.1")
def test_keeps_a_quote_despite_spacing_and_quote_marks():
    quote = 'número de "camas" que\nexistia era exatamente igual'
    summary = verify(draft(Evidence(speech_id="s2", quote=quote)), SPEECHES)
    assert summary.topics[0].statements[0].text == "As camas não aumentaram"
    assert summary.removed == []


@pytest.mark.covers("PLN-002.1")
@pytest.mark.parametrize(
    "evidence",
    [
        [],
        [Evidence(speech_id="s2", quote="o número de camas que existia era maior")],
        [Evidence(speech_id="s1", quote="era exatamente igual ao de 2018")],
        [Evidence(speech_id="s9", quote="era exatamente igual ao de 2018")],
        [Evidence(speech_id="s2", quote="camas")],
    ],
    ids=["none", "altered", "wrong speech", "unknown speech", "too short to prove anything"],
)
def test_removes_a_statement_without_a_real_quote(evidence):
    summary = verify(draft(*evidence), SPEECHES)
    assert summary.topics == []
    assert summary.removed == ["As camas não aumentaram"]


@pytest.mark.covers("PLN-002.2")
def test_reads_party_positions_from_the_result_sentence():
    decision = Decision(subject="2025-C", evidence=Evidence(speech_id="s1", quote=RESULT))
    [verified] = verify(DraftSummary(topics=[], decisions=[decision]), SPEECHES).decisions
    assert verified.vote.outcome == "rejected"
    assert verified.vote.in_favour == ["PS", "L", "PCP", "BE", "PAN", "JPP"]
    assert verified.vote.against == ["PSD", "IL", "CDS-PP"]
    assert verified.vote.abstained == ["CH"]


@pytest.mark.covers("PLN-002.2")
@pytest.mark.parametrize(
    ("sentence", "in_favour", "against", "abstained"),
    [
        (
            "Submetidas à votação, foram aprovadas, com os votos a favor do PSD e do CDS-PP, "
            "o voto contra do CH e as abstenções do PS e do L.",
            ["PSD", "CDS-PP"],
            ["CH"],
            ["PS", "L"],
        ),
        ("Submetido à votação, foi aprovado por unanimidade.", [], [], []),
    ],
)
def test_vote_sentence_variants(sentence, in_favour, against, abstained):
    vote = read_vote(sentence)
    assert vote.outcome == "approved"
    assert (vote.in_favour, vote.against, vote.abstained) == (in_favour, against, abstained)


@pytest.mark.covers("PLN-002.2")
def test_a_show_of_hands_without_a_result_is_not_a_vote():
    assert read_vote("Levantaram-se o CH, a IL, o L, o PCP, o BE e o PAN.") is None
