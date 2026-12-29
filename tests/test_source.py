import httpx
import pytest

from estadodoestado.models import SessionRef
from estadodoestado.source import (
    AccessRefused,
    PageNotFound,
    UnexpectedPage,
    download_page,
    find_latest,
    read_page,
)

REF = SessionRef.parse("17/02/021/2026-11-24")
HTML = """
<div id="pageTextRaw"><p>25 DE NOVEMBRO DE 2026 </p><p>5 </p>
<p> O Sr. Presidente: — Bom dia.</p></div>
<ul class="pagination">
  <li><a href="/catalogo/r3/dar/01/17/02/021/2026-11-24/4">Anterior</a></li>
  <li><a href="/catalogo/r3/dar/01/17/02/021/2026-11-24/75">75</a></li>
</ul>
"""


@pytest.mark.covers("PLN-001.1")
def test_reads_text_and_page_count():
    page = read_page(HTML, 5, REF.page_url(5))
    assert page.paragraphs == ["25 DE NOVEMBRO DE 2026", "5", "O Sr. Presidente: — Bom dia."]
    assert page.total == 75


@pytest.mark.covers("PLN-001.1")
def test_requests_only_the_plain_page_url():
    seen = []

    def site(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, text=HTML)

    with httpx.Client(transport=httpx.MockTransport(site)) as client:
        download_page(REF, 5, client)
    # robots.txt disallows /pesquisa, /pagina/export and URLs with search parameters.
    assert seen == ["https://debates.parlamento.pt/catalogo/r3/dar/01/17/02/021/2026-11-24/5"]


@pytest.mark.parametrize(("status", "error"), [(404, PageNotFound), (403, AccessRefused)])
def test_a_refusal_is_not_a_temporary_error(status, error):
    transport = httpx.MockTransport(lambda _: httpx.Response(status))
    with httpx.Client(transport=transport) as client, pytest.raises(error):
        download_page(REF, 999, client)


def test_finds_the_latest_published_session(monkeypatch):
    monkeypatch.setattr("estadodoestado.source.time.sleep", lambda _: None)
    root = "/catalogo/r3/dar/01"
    listings = {
        root: ["/16", "/17", "/17/02/022/2026-11-25/3"],
        f"{root}/17": ["/17/01", "/17/02"],
        f"{root}/17/02": ["/17/02/021/2026-11-24", "/17/02/022/2026-11-25"],
    }

    def site(request: httpx.Request) -> httpx.Response:
        links = [f'<a href="{root}{path}">x</a>' for path in listings[request.url.path]]
        return httpx.Response(200, text="".join(links))

    with httpx.Client(transport=httpx.MockTransport(site)) as client:
        assert find_latest(client) == SessionRef.parse("17/02/022/2026-11-25")


def test_a_page_without_transcript_is_an_error():
    with pytest.raises(UnexpectedPage):
        read_page("<p>Estamos em manutenção</p>", 1, "url")


@pytest.mark.parametrize("value", ["17/02/021/2026-11-24", REF.page_url(5)])
def test_reference_from_short_form_or_link(value):
    assert SessionRef.parse(value) == REF


def test_reference_rejects_anything_else():
    with pytest.raises(ValueError, match="not a session reference"):
        SessionRef.parse("../../etc/passwd")
