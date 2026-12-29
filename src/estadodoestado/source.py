"""Read transcript pages from debates.parlamento.pt.

The site's robots.txt disallows its search, export and PDF paths and asks for two
seconds between requests. This module only uses the catalogue and plain page
URLs. The pause between pages is in activities.py.

Feature: PLN-001
"""

import re
import time

import httpx
from bs4 import BeautifulSoup

from estadodoestado.models import BASE_URL, Page, SessionRef

# robots.txt asks for this pause between requests.
SECONDS_BETWEEN_REQUESTS = 2

# The site refuses the default names of HTTP libraries, so this program gives its own.
HEADERS = {"User-Agent": "plenary-transcript-reader/0.1 (automated; one page every 2 seconds)"}


class PageNotFound(Exception):
    """The session or page doesn't exist, so trying again won't help."""


class AccessRefused(Exception):
    """The site doesn't want this request. Stop, rather than keep asking."""


class UnexpectedPage(Exception):
    """The site answered, but not with a transcript page we understand."""


def find_latest(client: httpx.Client) -> SessionRef:
    """Follow the catalogue: newest legislature, then newest session, then newest issue.

    Transcripts are published weeks after the debate, so this isn't the last one held.
    """
    path = ""
    for part in (r"/\d{2}", r"/\d{2}", r"/\d{3}/\d{4}-\d{2}-\d{2}"):
        html = _get(BASE_URL + path, client)
        time.sleep(SECONDS_BETWEEN_REQUESTS)
        links = [link["href"] for link in BeautifulSoup(html, "html.parser").select("a[href]")]
        start = httpx.URL(BASE_URL).path + path
        found = [m[1] for link in links if (m := re.fullmatch(f"{start}({part})", link))]
        if not found:
            raise UnexpectedPage(f"no entries in {BASE_URL + path}")
        path += max(found)
    return SessionRef.parse(path)


def download_page(ref: SessionRef, number: int, client: httpx.Client) -> Page:
    url = ref.page_url(number)
    return read_page(_get(url, client), number, url)


def _get(url: str, client: httpx.Client) -> str:
    response = client.get(url, headers=HEADERS)
    if response.status_code == 404:
        raise PageNotFound(url)
    if response.status_code in (401, 403):
        raise AccessRefused(f"{url} answered {response.status_code}")
    response.raise_for_status()
    return response.text


def read_page(html: str, number: int, url: str) -> Page:
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one("#pageTextRaw")
    if body is None:
        raise UnexpectedPage(f"no transcript text in {url}")
    links = [link.get("href", "") for link in soup.select("ul.pagination a")]
    pages = [int(m[1]) for link in links if (m := re.search(r"/\d{4}-\d{2}-\d{2}/(\d+)$", link))]
    return Page(
        number=number,
        total=max([number, *pages]),
        url=url,
        paragraphs=[p.get_text().strip() for p in body.find_all("p")],
    )
