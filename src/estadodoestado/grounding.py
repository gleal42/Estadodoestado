"""Check a drafted summary against the transcript, without a model.

A statement stays only if each of its quotes is really in the speech it names. Party
positions are never taken from the model: they are read from the quoted vote sentence.
That sentence doesn't say what was voted on, so the announcement before it is checked too.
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

RESULT = re.compile(r"Submetid[ao]s?\s+à\s+votação[^.]*\.")
# "2062-C" or "110/XVII", but not laws, such as "Decreto-Lei n.º 37-A/2025".
PROPOSAL = re.compile(r"\b\d+-[A-Z]\d*\b(?!/)|\b\d+/[IVX]+\b")
# Parts are voted on separately: "n.º 3", "alínea a)", "subalínea ii)", "o corpo do artigo".
PART = re.compile(r"\bn\.º\s\d+\b(?![/-])|(?<![\w(])(?:[a-z]|[ivx]+)\)|\b[Cc]orpo\b")
ARTICLE = re.compile(r"\b[Aa]rtigos?\s(\d+\.º(?:-[A-Z]+)?)")
SAME_ARTICLE = re.compile(r"\bartigo\b(?!\s\d)")


def verify(draft: DraftSummary, speeches: list[Speech]) -> Summary:
    text_by_id = {speech.id: speech.text for speech in speeches}
    by_id = {speech_id: _plain(text) for speech_id, text in text_by_id.items()}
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
        said = text_by_id.get(decision.evidence.speech_id, "")
        if (
            vote
            and is_quoted(decision.evidence, by_id)
            and is_result_of(decision.subject, decision.evidence.quote, said)
        ):
            decisions.append(
                VerifiedDecision(subject=decision.subject, evidence=decision.evidence, vote=vote)
            )
        else:
            removed.append(decision.subject)

    return Summary(topics=topics, decisions=decisions, removed=removed)


def misquotes(draft: DraftSummary, speeches: list[Speech]) -> list[tuple[str, Evidence]]:
    """Each quote that isn't in the speech it names, with the claim it was given for.

    Leaves out quotes from speeches that don't exist, which can't be looked up.
    """
    by_id = {speech.id: _plain(speech.text) for speech in speeches}
    claims = [(s.text, e) for topic in draft.topics for s in topic.statements for e in s.evidence]
    claims += [(decision.subject, decision.evidence) for decision in draft.decisions]
    return [(text, e) for text, e in claims if e.speech_id in by_id and not is_quoted(e, by_id)]


def is_quoted(evidence: Evidence, plain_text_by_id: dict[str, str]) -> bool:
    quote = _plain(evidence.quote)
    return len(quote) >= MIN_QUOTE_CHARS and quote in plain_text_by_id.get(evidence.speech_id, "")


def is_result_of(subject: str, quote: str, said: str) -> bool:
    """Whether what was announced just before the quoted result is what the subject names.

    Votes on different proposals can have the same result sentence, so one match is enough.
    """
    return any(_same_vote(subject, announced) for announced in _announcements(quote, said))


def _same_vote(subject: str, announced: str) -> bool:
    proposals = set(PROPOSAL.findall(subject))
    announced_proposals = set(PROPOSAL.findall(announced))
    # A subject that leaves out the announced number can't be checked.
    if bool(proposals) != bool(announced_proposals) or not proposals <= announced_proposals:
        return False
    if not _parts(subject) <= _parts(announced):
        return False
    # "Do mesmo artigo" doesn't say which one, so there is nothing to compare.
    return bool(SAME_ARTICLE.search(announced)) or (
        set(ARTICLE.findall(subject)) <= set(ARTICLE.findall(announced))
    )


def _parts(text: str) -> set[str]:
    return {part.lower() for part in PART.findall(text)}


def _announcements(quote: str, said: str) -> list[str]:
    """What was said between the previous result and each place where the quoted one appears."""
    quote, found, start = _plain(quote), [], 0
    for result in RESULT.finditer(said):
        sentence = _plain(result[0])
        if quote in sentence or sentence in quote:
            found.append(said[start : result.start()])
        start = result.end()
    return found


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
