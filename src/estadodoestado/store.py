"""Keep transcripts and summaries on disk, outside git.

Files are enough while there is no website. The class is the only code that knows
where things are kept, so a database can replace it later.

Feature: PLN-001
Feature: PLN-002
"""

import os
from pathlib import Path

from estadodoestado.models import DraftAnswer, Page, Session, SessionRef, Summary


class Store:
    def __init__(self, root: Path | None = None):
        self.root = root or Path(os.environ.get("ESTADO_DATA_DIR", "data"))

    def page(self, ref: SessionRef, number: int) -> Page | None:
        path = self._page_path(ref, number)
        return Page.model_validate_json(path.read_text("utf-8")) if path.exists() else None

    def pages(self, ref: SessionRef, total: int) -> list[Page]:
        pages = [self.page(ref, number) for number in range(1, total + 1)]
        missing = [number for number, page in enumerate(pages, start=1) if page is None]
        if missing:
            raise FileNotFoundError(f"{ref.key}: pages not downloaded: {missing}")
        return pages

    def save_page(self, ref: SessionRef, page: Page) -> None:
        self._write(self._page_path(ref, page.number), page)

    def session(self, ref: SessionRef) -> Session:
        return Session.model_validate_json(self._path(ref, "session").read_text("utf-8"))

    def save_session(self, ref: SessionRef, session: Session) -> None:
        self._write(self._path(ref, "session"), session)

    def draft(self, ref: SessionRef) -> DraftAnswer:
        return DraftAnswer.model_validate_json(self._path(ref, "draft").read_text("utf-8"))

    def save_draft(self, ref: SessionRef, draft: DraftAnswer) -> None:
        self._write(self._path(ref, "draft"), draft)

    def save_summary(self, ref: SessionRef, summary: Summary) -> Path:
        return self._write(self._path(ref, "summary"), summary)

    def _path(self, ref: SessionRef, name: str) -> Path:
        return self.root / ref.key / f"{name}.json"

    def _page_path(self, ref: SessionRef, number: int) -> Path:
        return self._path(ref, f"pages/{number:03}")

    @staticmethod
    def _write(path: Path, model) -> Path:
        """Write to a temporary file first, so a crash can't leave half a file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_text(model.model_dump_json(indent=2), "utf-8")
        partial.replace(path)
        return path
