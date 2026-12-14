"""Wikipedia API access and article text extraction."""
from __future__ import annotations

import re

from quiz import config

__all__ = ["API_URL", "USER_AGENT", "WikipediaClient", "article_sections", "chunk_articles"]

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "NLPQuizAgent/1.0 (https://github.com/tomnnnn/nlp-project)"


class WikipediaClient:
    """Small MediaWiki action-API client that is aware of a question deadline."""

    def __init__(
        self,
        api_url: str = API_URL,
        user_agent: str = USER_AGENT,
        http_timeout: float | None = None,
    ):
        self.api_url = api_url
        self.user_agent = user_agent
        self.http_timeout = (
            config.CONFIG["http_timeout"] if http_timeout is None else http_timeout
        )

    def get(self, params: dict, state, reserve: float = 0.0, url: str | None = None) -> dict:
        """GET an action-API endpoint with the remaining question budget as timeout."""
        import requests

        state.check()
        timeout = min(self.http_timeout, state.remaining() - reserve)
        if timeout <= 0:
            raise TimeoutError("Time reserved for the final answer.")
        response = requests.get(
            url or self.api_url,
            params={"format": "json", "formatversion": 2, **params},
            headers={"User-Agent": self.user_agent},
            timeout=timeout,
        )
        state.check()
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise RuntimeError("Wikipedia: " + data["error"].get("info", str(data["error"])))
        return data


def article_sections(html: str) -> list[tuple[str, str]]:
    """Split parsed MediaWiki HTML into ``(section, text)`` pairs."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select(
        "script, style, nav, .navbox, .vertical-navbox, "
        ".reference, .reflist, .mw-editsection, .mw-references-wrap"
    ):
        node.decompose()
    for node in soup.find_all("math"):
        node.replace_with(node.get("alttext") or node.get_text(" ", strip=True))
    blocks = {"p", "ul", "ol", "table", "h2", "h3", "h4", "h5", "h6"}
    section, parts, sections = "Introduction", [], []
    for node in soup.find_all(list(blocks)):
        if any(parent.name in blocks for parent in node.parents):
            continue
        if node.name.startswith("h"):
            if parts:
                sections.append((section, "\n".join(parts)))
            section, parts = node.get_text(" ", strip=True), []
        elif node.name == "table":
            rows = []
            for row in node.find_all("tr"):
                cells = row.find_all(["th", "td"], recursive=False)
                if cells:
                    rows.append(" | ".join(cell.get_text(" ", strip=True) for cell in cells))
            parts.append("\n".join(rows))
        else:
            parts.append(node.get_text(" ", strip=True))
    if parts:
        sections.append((section, "\n".join(parts)))
    return sections


def chunk_articles(
    articles: list[dict],
    chunk_words: int | None = None,
    overlap_words: int | None = None,
) -> list[dict]:
    """Split article sections into overlapping word windows."""
    size = config.CONFIG["chunk_words"] if chunk_words is None else chunk_words
    overlap = config.CONFIG["overlap_words"] if overlap_words is None else overlap_words
    if not 0 <= overlap < size:
        raise ValueError("overlap_words must be smaller than chunk_words.")
    passages = []
    for article in articles:
        for section, text in article["sections"]:
            if section.casefold() in {
                "references",
                "notes",
                "external links",
                "see also",
                "further reading",
            }:
                continue
            words = text.split()
            for start in range(0, len(words), size - overlap):
                passages.append(
                    {
                        "title": article["title"],
                        "url": article["url"],
                        "section": section,
                        "start": start,
                        "text": " ".join(words[start : start + size]),
                    }
                )
                if start + size >= len(words):
                    break
    return passages
