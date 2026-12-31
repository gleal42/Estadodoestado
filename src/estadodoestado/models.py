"""Data passed between the steps.

Feature: PLN-001
Feature: PLN-002
"""

import re
from typing import Literal

from pydantic import BaseModel, Field

BASE_URL = "https://debates.parlamento.pt/catalogo/r3/dar/01"


class SessionRef(BaseModel):
    """Identifies one issue of the Diário da Assembleia da República, I Série."""

    legislature: str = Field(pattern=r"^\d{2}$")
    session: str = Field(pattern=r"^\d{2}$")
    number: str = Field(pattern=r"^\d{3}$")
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")

    @classmethod
    def parse(cls, value: str) -> "SessionRef":
        """Accept '17/02/021/2026-11-24' or a debates.parlamento.pt link."""
        match = re.search(r"(\d{2})/(\d{2})/(\d{3})/(\d{4}-\d{2}-\d{2})(?:/\d+)?/?$", value)
        if not match:
            raise ValueError(f"not a session reference: {value!r}")
        legislature, session, number, date = match.groups()
        return cls(legislature=legislature, session=session, number=number, date=date)

    @property
    def key(self) -> str:
        return f"{self.legislature}-{self.session}-{self.number}-{self.date}"

    def page_url(self, page: int) -> str:
        path = f"{self.legislature}/{self.session}/{self.number}/{self.date}"
        return f"{BASE_URL}/{path}/{page}"


class Page(BaseModel):
    number: int
    total: int
    url: str
    paragraphs: list[str]


class Speech(BaseModel):
    id: str
    speaker: str
    party: str | None
    page: int
    url: str
    text: str


class Session(BaseModel):
    official_summary: str
    speeches: list[Speech]


# What the model is asked to write. Field descriptions are part of the prompt.


class Evidence(BaseModel):
    speech_id: str = Field(description="Id of the speech the quote comes from, such as s12")
    quote: str = Field(description="One contiguous passage copied exactly from that speech")


class Statement(BaseModel):
    text: str = Field(description="One factual sentence in European Portuguese")
    evidence: list[Evidence]


class Topic(BaseModel):
    title: str
    statements: list[Statement]


class Decision(BaseModel):
    subject: str = Field(
        description="What was voted on, in European Portuguese, with the number of the proposal "
        "as announced just before the result, such as 'Proposta 2062-C, da IL, ...'"
    )
    evidence: Evidence = Field(
        description="The official result sentence, such as 'Submetida à votação, foi aprovada, ...'"
    )


class DraftSummary(BaseModel):
    topics: list[Topic]
    decisions: list[Decision]


class CorrectedQuote(BaseModel):
    number: int = Field(description="The number of the item")
    quote: str = Field(description="One contiguous passage copied exactly from the item's speech")


class Corrections(BaseModel):
    quotes: list[CorrectedQuote]


class DraftAnswer(BaseModel):
    draft: DraftSummary
    model: str


# What is stored and shown, after the code has checked the draft.


class Vote(BaseModel):
    outcome: Literal["approved", "rejected"]
    in_favour: list[str]
    against: list[str]
    abstained: list[str]


class VerifiedDecision(BaseModel):
    subject: str
    evidence: Evidence
    vote: Vote


class Summary(BaseModel):
    topics: list[Topic]
    decisions: list[VerifiedDecision]
    removed: list[str] = Field(description="Draft statements dropped for lack of evidence")
    model: str = ""
    prompt_version: str = ""
