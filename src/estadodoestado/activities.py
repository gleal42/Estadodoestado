"""The steps that Temporal runs and retries. Each one is safe to run twice.

Feature: PLN-001
Feature: PLN-002
"""

import logging
import time

import httpx
import mlflow
from temporalio import activity

from estadodoestado import llm, parsing, source, summary
from estadodoestado.models import SessionRef
from estadodoestado.store import Store

log = logging.getLogger(__name__)


class Activities:
    def __init__(
        self,
        store: Store,
        http: httpx.Client,
        ask: summary.Ask = llm.ask,
        pause: float = source.SECONDS_BETWEEN_REQUESTS,
    ):
        self.store = store
        self.http = http
        self.ask = ask
        self.pause = pause

    @activity.defn
    def download_page(self, ref: SessionRef, number: int) -> int:
        """Save one page, unless it is saved already, and return the page count."""
        page = self.store.page(ref, number)
        if page is None:
            try:
                page = source.download_page(ref, number, self.http)
            finally:
                time.sleep(self.pause)
            self.store.save_page(ref, page)
            log.info("%s: saved page %d of %d", ref.key, number, page.total)
        return page.total

    @activity.defn
    def missing_pages(self, ref: SessionRef, total: int) -> list[int]:
        missing = [n for n in range(1, total + 1) if self.store.page(ref, n) is None]
        log.info("%s: %d of %d pages still to download", ref.key, len(missing), total)
        return missing

    @activity.defn
    def split_session(self, ref: SessionRef, total: int) -> None:
        session = parsing.parse_session(self.store.pages(ref, total))
        self.store.save_session(ref, session)
        log.info("%s: split into %d speeches", ref.key, len(session.speeches))

    @activity.defn
    def draft_summary(self, ref: SessionRef) -> None:
        speeches = self.store.session(ref).speeches
        with _traces_of(ref):
            draft = summary.draft(speeches, self.ask)
        self.store.save_draft(ref, draft)

    @activity.defn
    def correct_quotes(self, ref: SessionRef) -> None:
        speeches = self.store.session(ref).speeches
        with _traces_of(ref):
            draft = summary.correct(self.store.draft(ref), speeches, self.ask)
        self.store.save_draft(ref, draft)

    @activity.defn
    def check_summary(self, ref: SessionRef) -> str:
        speeches = self.store.session(ref).speeches
        with _traces_of(ref):
            checked = summary.check(self.store.draft(ref), speeches)
        path = self.store.save_summary(ref, checked)
        log.info("%s: summary saved in %s", ref.key, path)
        return str(path)


def _traces_of(ref: SessionRef):
    """Group the steps in MLflow by plenary session. Each step has a trace of its own,
    because Temporal may run them hours apart, or in different processes."""
    return mlflow.tracing.context(session_id=ref.key)
