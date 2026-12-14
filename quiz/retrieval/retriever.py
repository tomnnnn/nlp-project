"""Planned Wikipedia retrieval with optional Wikidata facts."""
from __future__ import annotations

from quiz import config
from quiz.llm import ModelBackend, default_backend

from .ranking import PassageRanker
from .wikidata import FACT_FIELDS, WikidataClient
from .wikipedia import WikipediaClient, article_sections

__all__ = ["WikipediaRetriever"]


class WikipediaRetriever:
    """Resolve a planned query, fetch articles and rank their passages.

    The notebook's planner supplies ``query``, ``focus`` and ``field``.  This
    class performs the exact lookup sequence used there: title resolution or
    search, article parsing, passage ranking and an optional Wikidata fact.
    """

    def __init__(
        self,
        backend: ModelBackend | None = None,
        wikipedia: WikipediaClient | None = None,
        wikidata: WikidataClient | None = None,
        ranker: PassageRanker | None = None,
    ):
        self.backend = backend or default_backend()
        self.wikipedia = wikipedia or WikipediaClient()
        self.wikidata = wikidata or WikidataClient(self.wikipedia)
        self.ranker = ranker or PassageRanker(self.backend)

    def title_lookup(self, question: dict, action: dict, state, round_number: int) -> dict:
        """Run one planned lookup and return passages plus optional facts."""
        import requests

        query, focus, field = (action[key] for key in ("query", "focus", "field"))
        reserve = config.CONFIG["final_reserve_seconds"]
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": 0,
            "srlimit": config.CONFIG["articles_per_search"],
            "srprop": "",
        }
        if "|" not in query and "\x1f" not in query:
            params.update(titles=query, redirects=1, prop="pageprops")
        result = self.wikipedia.get(params, state, reserve=reserve)["query"]
        page = next(
            (
                item
                for item in result.get("pages", [])
                if item.get("ns", 0) == 0
                and "pageid" in item
                and "disambiguation" not in item.get("pageprops", {})
            ),
            None,
        )
        hits = [page] if page else result.get("search", [])
        state.record(
            stage="entity_lookup",
            requested=query,
            resolved=page["title"] if page else None,
        )
        articles = []
        for hit in hits:
            if state.remaining() <= reserve:
                break
            try:
                parsed = self.wikipedia.get(
                    {
                        "action": "parse",
                        "pageid": hit["pageid"],
                        "prop": "text|properties",
                        "redirects": 1,
                    },
                    state,
                    reserve=reserve,
                )["parse"]
            except (requests.RequestException, TimeoutError, RuntimeError, ValueError) as error:
                state.check()
                state.record(stage="article_unavailable", title=hit["title"], reason=str(error))
                continue
            properties = parsed.get("properties", [])
            if "disambiguation" in properties or (
                isinstance(properties, list)
                and any(prop.get("name") == "disambiguation" for prop in properties)
            ):
                continue
            articles.append(
                {
                    "title": parsed["title"],
                    "url": f"https://en.wikipedia.org/?curid={parsed['pageid']}",
                    "sections": article_sections(parsed["text"]),
                }
            )
        passages = self.ranker.rank(question, query, focus, articles, state, round_number)

        qid = page.get("pageprops", {}).get("wikibase_item") if page else None
        facts = []
        if qid and field in FACT_FIELDS and state.remaining() > reserve:
            state.record(stage="wikidata_lookup", wikidata_id=qid, field=field)
            try:
                facts = self.wikidata.linked_facts(qid, field, state)
            except (requests.RequestException, TimeoutError, ValueError, RuntimeError, KeyError) as error:
                state.check()
                state.record(stage="wikidata_unavailable", reason=str(error))
            if facts:
                state.record(
                    stage="wikidata",
                    entity=page["title"],
                    wikidata_id=qid,
                    field=field,
                    facts=facts,
                )
                facts = [f"Wikidata for {page['title']} ({qid})", *facts]
        return {"query": query, "focus": focus, "passages": passages, "facts": facts}
