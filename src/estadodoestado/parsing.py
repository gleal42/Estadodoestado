"""Split transcript pages into speeches.

Feature: PLN-001
"""

import re

from estadodoestado.models import Page, Session, Speech

# Printed at the top of each page: issue number, date and page number.
PAGE_HEADER = re.compile(r"^(|\d+|I SÉRIE — NÚMERO \d+|\d{1,2} DE [A-ZÇ]+ DE \d{4})$")
HEADER_LINES = 4

# "O Sr. Rui Rocha (IL): —", "A Sr.ª Presidente: —", "Vozes do CH: —"
SPEAKER = re.compile(
    r"(?<!\w)(?:(?:O\s+Sr\.|A\s+Sr\.ª|Os\s+Srs\.|As\s+Sr\.as)\s+(?P<name>[^:—.]{1,140})"
    r"|(?P<voices>(?:Vozes|Uma\s+voz)\s[^:—.]{1,60})):\s*—\s*"
)
PARTY = re.compile(r"^(.*?)\s*\(([A-Z]{1,4}(?:-[A-Z]{2,3})?)\)$")


class UnsupportedTranscript(Exception):
    """No speaker lines found. Issues from the 2000s and earlier use another layout."""


def parse_session(pages: list[Page]) -> Session:
    text, starts = _join(pages)
    marks = list(SPEAKER.finditer(text))
    if not marks:
        raise UnsupportedTranscript("no speaker lines found")

    speeches = []
    ends = [mark.start() for mark in marks[1:]] + [len(text)]
    for index, (mark, end) in enumerate(zip(marks, ends, strict=True), start=1):
        label = _squash(mark["name"] or mark["voices"])
        with_party = PARTY.match(label)
        page = next(page for start, page in reversed(starts) if start <= mark.start())
        speeches.append(
            Speech(
                id=f"s{index}",
                speaker=with_party[1] if with_party else label,
                party=with_party[2] if with_party else None,
                page=page.number,
                url=page.url,
                text=_squash(text[mark.end() : end]),
            )
        )
    front_matter = _squash(text[: marks[0].start()])
    _, _, official = front_matter.partition("S U M Á R I O")
    return Session(official_summary=official.strip(), speeches=speeches)


def _join(pages: list[Page]) -> tuple[str, list[tuple[int, Page]]]:
    """Join the pages without their headers, noting where each page starts."""
    text, starts = "", []
    for page in pages:
        head, rest = page.paragraphs[:HEADER_LINES], page.paragraphs[HEADER_LINES:]
        kept = [p for p in head if not PAGE_HEADER.match(p)] + rest
        starts.append((len(text), page))
        text += "\n".join(kept) + "\n"
    return text, starts


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
