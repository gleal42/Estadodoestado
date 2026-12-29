"""Check a drafted summary against the transcript, without a model.

A statement stays only if each of its quotes is really in the speech it names. Party
positions are never taken from the model: they are read from the quoted vote sentence.
This doesn't prove that a quote supports the statement; the evals judge that.

Feature: PLN-002
"""

import re

from estadodoestado.models import (
    DraftSummary,
    Evidence,
    Speech,
    Summary,
    Topic,
    VerifiedDecision,
    Vote,
)

MIN_QUOTE_CHARS = 15

POSITION = re.compile(
    r"(votos?\s+a\s+favor|votos?\s+contra|abstenç(?:ão|ões))\s+(.*?)"
    r"(?=(?:,|\se)\s+(?:(?:os?|as?)\s+)?(?:votos?|abstenç)|\.|$)",
    re.S,
)
PARTY = re.compile(r"\bd[aeo]s?\s+([A-Z]{1,4}(?:-[A-Z]{2,3})?)\b")


def verify(draft: DraftSummary, speeches: list[Speech]) -> Summary:
    by_id = {speech.id: _plain(speech.text) for speech in speeches}
    removed: list[str] = []

    topics = []
    for topic in draft.topics:
        kept = []
        for statement in topic.statements:
            if statement.evidence and all(is_quoted(e, by_id) for e in statement.evidence):
                kept.append(statement)
            else:
                removed.append(statement.text)
        if kept:
            topics.append(Topic(title=topic.title, statements=kept))

    decisions = []
    for decision in draft.decisions:
        vote = read_vote(decision.evidence.quote)
        if vote and is_quoted(decision.evidence, by_id):
            decisions.append(
                VerifiedDecision(subject=decision.subject, evidence=decision.evidence, vote=vote)
            )
        else:
            removed.append(decision.subject)

    return Summary(topics=topics, decisions=decisions, removed=removed)


def is_quoted(evidence: Evidence, plain_text_by_id: dict[str, str]) -> bool:
    quote = _plain(evidence.quote)
    return len(quote) >= MIN_QUOTE_CHARS and quote in plain_text_by_id.get(evidence.speech_id, "")


def read_vote(sentence: str) -> Vote | None:
    """Read 'Submetida à votação, foi rejeitada, com os votos contra do PSD, ...'."""
    outcome = re.search(r"\bfo(?:i|ram)\s+(aprovad|rejeitad)[ao]s?\b", sentence)
    if not outcome:
        return None
    positions: dict[str, list[str]] = {"favor": [], "contra": [], "abst": []}
    for kind, parties in POSITION.findall(sentence):
        key = next(key for key in positions if key in kind)
        positions[key] += PARTY.findall(parties)
    return Vote(
        outcome="approved" if outcome[1] == "aprovad" else "rejected",
        in_favour=positions["favor"],
        against=positions["contra"],
        abstained=positions["abst"],
    )


def _plain(text: str) -> str:
    """Ignore case, spacing and quote style: line breaks in the source are arbitrary."""
    return re.sub(r"[\s\"'«»“”‘’]+", "", text).casefold()
