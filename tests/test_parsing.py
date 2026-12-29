import pytest

from estadodoestado.models import Page
from estadodoestado.parsing import UnsupportedTranscript, parse_session


def page(number: int, *paragraphs: str) -> Page:
    return Page(number=number, total=3, url=f"https://example.test/{number}", paragraphs=paragraphs)


@pytest.mark.covers("PLN-001.3")
def test_splits_speakers_and_keeps_the_official_summary_apart():
    session = parse_session(
        [
            page(1, "XVII LEGISLATURA", "S U M Á R I O", "O Presidente declarou aberta a sessão."),
            page(
                2,
                "I SÉRIE — NÚMERO 21",
                "",
                "2",
                "O Sr. Presidente: — Tem a palavra.  O Sr. Paulo Núncio (CDS-PP): — O Orçamento",
                "reduz impostos;…  Vozes do CH: — Não!  A Sr.ª Inês Real (PAN): — Discordo.",
            ),
        ]
    )
    assert session.official_summary == "O Presidente declarou aberta a sessão."
    assert [(s.id, s.speaker, s.party, s.text) for s in session.speeches] == [
        ("s1", "Presidente", None, "Tem a palavra."),
        ("s2", "Paulo Núncio", "CDS-PP", "O Orçamento reduz impostos;…"),
        ("s3", "Vozes do CH", None, "Não!"),
        ("s4", "Inês Real", "PAN", "Discordo."),
    ]


@pytest.mark.covers("PLN-001.3")
def test_a_speech_continues_over_the_page_break_and_links_to_its_first_page():
    [first, second] = parse_session(
        [
            page(
                2, "I SÉRIE — NÚMERO 21", "", "2", "O Sr. Presidente: — Não vou dar a palavra para"
            ),
            page(
                3, "25 DE NOVEMBRO DE 2026", "3", "interpelação. O Sr. Rui Rocha (IL): — Obrigado."
            ),
        ]
    ).speeches
    assert first.text == "Não vou dar a palavra para interpelação."
    assert (first.page, first.url) == (2, "https://example.test/2")
    assert (second.page, second.url) == (3, "https://example.test/3")


@pytest.mark.covers("PLN-001.3")
def test_a_government_role_is_not_a_party():
    [speech] = parse_session(
        [page(2, "O Sr. Ministro de Estado e das Finanças (Joaquim Miranda Sarmento): — Bom dia.")]
    ).speeches
    assert speech.speaker == "Ministro de Estado e das Finanças (Joaquim Miranda Sarmento)"
    assert speech.party is None


def test_older_layouts_fail_loudly():
    with pytest.raises(UnsupportedTranscript):
        parse_session([page(2, "O Sr. António Filipe (PCP): - Neste ponto, tem toda a razão!")])
