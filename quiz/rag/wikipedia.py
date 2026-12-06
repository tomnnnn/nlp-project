"""Wikipedia and Wikidata API access plus article-to-text conversion."""
from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import quote

import requests

from quiz import config

API_URL = config.WIKI_API


class _ArticleParser(HTMLParser):
    """Turn MediaWiki HTML into plain text, keeping headings and table cells."""

    _VOID = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }
    _DROP_TAGS = {"script", "style", "noscript", "svg"}
    _DROP_CLASSES = {
        "navbox", "vertical-navbox", "mw-editsection", "reference", "references",
        "reflist", "mw-references-wrap", "toc", "catlinks", "printfooter",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0
        self.cell_depth = 0
        self.heading: list[str] | None = None
        self.heading_level = 2

    def _write(self, text: str) -> None:
        if self.heading is not None:
            self.heading.append(text)
        else:
            self.parts.append(text)

    def _break(self) -> None:
        self._write(" " if self.cell_depth else "\n")

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if self.skip_depth:
            if tag not in self._VOID:
                self.skip_depth += 1
            return
        classes = set((attributes.get("class") or "").split())
        if (
            tag in self._DROP_TAGS
            or classes & self._DROP_CLASSES
            or attributes.get("role") == "navigation"
        ):
            if tag not in self._VOID:
                self.skip_depth = 1
            return
        if tag == "math" and attributes.get("alttext"):
            self._write(attributes["alttext"])
            self.skip_depth = 1  # avoid duplicating the MathML/TeX rendering
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._break()
            self.heading = []
            self.heading_level = max(2, int(tag[1]))
        elif tag in {"td", "th"}:
            self.cell_depth += 1
        elif tag in {"p", "div", "table", "tr", "ul", "ol", "li", "br", "dl", "dt", "dd"}:
            self._break()

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self._VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.skip_depth:
            if tag not in self._VOID:
                self.skip_depth -= 1
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and self.heading is not None:
            title = " ".join("".join(self.heading).split())
            self.heading = None
            self.parts.append(f"\n{'=' * self.heading_level} {title} {'=' * self.heading_level}\n")
        elif tag in {"td", "th"}:
            self.cell_depth = max(0, self.cell_depth - 1)
            self._write(" | ")
        elif tag in {"p", "div", "table", "tr", "ul", "ol", "li", "dl", "dt", "dd"}:
            self._break()

    def handle_data(self, data):
        if not self.skip_depth:
            # Source-code indentation must not split a table row into fragments.
            self._write(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        lines = []
        for line in "".join(self.parts).splitlines():
            line = " ".join(line.split()).strip(" |").strip()
            if line:
                lines.append(line)
        return "\n".join(lines)


def html_to_text(source: str) -> str:
    parser = _ArticleParser()
    parser.feed(source)
    parser.close()
    return parser.text()


def section_texts(text: str):
    """Yield ``(section, text)`` pairs from text produced by ``html_to_text``."""
    section, lines = "Introduction", []
    for line in text.splitlines():
        if line.startswith("=="):
            yield section, " ".join(lines)
            section, lines = line.strip("= "), []
        else:
            lines.append(line)
    yield section, " ".join(lines)


def _pages(data: dict) -> list[dict]:
    """formatversion=2 returns a list; older servers return a dict keyed by id."""
    pages = data.get("query", {}).get("pages", [])
    return list(pages.values()) if isinstance(pages, dict) else list(pages)


class Wikipedia:
    """Small client for the MediaWiki action API."""

    def __init__(self, api_url: str = API_URL, timeout: float = config.HTTP_TIMEOUT):
        self.api_url = api_url
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": config.USER_AGENT})

    def _get(self, params: dict, url: str | None = None) -> dict:
        response = self.session.get(
            url or self.api_url,
            params={"format": "json", "formatversion": 2, **params},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            error = data["error"]
            raise RuntimeError(f"Wikipedia: {error.get('code')}: {error.get('info')}")
        return data

    def search_hits(self, query: str, limit: int = 3) -> list[dict]:
        """Return search results (pageid/title) for a query."""
        query = " ".join(query.split())
        if not query:
            return []
        if len(query) > 300:  # the API limit
            query = query[:300].rsplit(" ", 1)[0]
        data = self._get({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": 0,
            "srlimit": limit,
            "srprop": "",
        })
        return data.get("query", {}).get("search", [])

    def page(self, title: str) -> dict | None:
        """Resolve an exact title to a non-disambiguation page."""
        data = self._get({
            "action": "query",
            "titles": title,
            "redirects": 1,
            "prop": "pageprops",
        })
        pages = _pages(data)
        if not pages:
            return None
        page = pages[0]
        if "pageid" not in page or "missing" in page:
            return None
        if "disambiguation" in page.get("pageprops", {}):
            return None
        return page

    def article(self, pageid: int) -> dict | None:
        """Fetch and parse one article; ``None`` for a disambiguation page."""
        data = self._get({
            "action": "parse",
            "pageid": pageid,
            "prop": "text|properties",
            "redirects": 1,
        })
        parsed = data["parse"]
        properties = parsed.get("properties") or []
        if isinstance(properties, list):
            names = {item.get("name") for item in properties if isinstance(item, dict)}
        else:
            names = set(properties)
        if "disambiguation" in names:
            return None

        title = parsed["title"]
        return {
            "title": title,
            "pageid": parsed["pageid"],
            "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()"),
            "sections": list(section_texts(html_to_text(parsed["text"]))),
        }

    def articles(self, query: str, limit: int = 3) -> list[dict]:
        """Search Wikipedia and return up to ``limit`` parsed articles."""
        hits = self.search_hits(query, limit=limit)
        if not hits:
            return []

        pageids = [str(hit["pageid"]) for hit in hits]
        props = self._get({
            "action": "query",
            "pageids": "|".join(pageids),
            "prop": "pageprops",
        })
        wikibase = {
            str(page.get("pageid")): page.get("pageprops", {}).get("wikibase_item")
            for page in _pages(props)
        }

        articles = []
        for hit in hits:
            try:
                article = self.article(hit["pageid"])
            except (requests.RequestException, RuntimeError, ValueError):
                continue
            if article is not None:
                article["wikibase_item"] = wikibase.get(str(hit["pageid"]))
                articles.append(article)
        return articles

    def entity(self, title: str) -> dict | None:
        """Look up a page's Wikidata id without parsing the whole article."""
        page = self.page(title)
        if page is None:
            return None
        return {
            "title": page["title"],
            "pageid": page["pageid"],
            "wikibase_item": page.get("pageprops", {}).get("wikibase_item"),
        }
