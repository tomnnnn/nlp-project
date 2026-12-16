import math
import re
from collections import Counter

import requests

import models
from config import CONFIG
from prompts import question_text

API_URL = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "NLPQuizAgent/1.0 (https://github.com/tomnnnn/nlp-project)"

STOPWORDS = set("a an the and or of to in on at by for from with as is are was were be "
                "which what who where when how following question answer option".split())

FACT_FIELDS = {
    "birth_place": ("P19",), "birth_date": ("P569",), "spouse": ("P26",),
    "director": ("P57",), "performer": ("P175",), "based_on": ("P144",),
    "release_date": ("P580", "P577", "P571"), "creator": ("P170", "P50"),
    "location": ("P131", "P17"), "parent": ("P22", "P25"),
}

FACT_LABELS = {
    "P19": "place of birth", "P569": "date of birth", "P26": "spouse",
    "P57": "director", "P175": "performer", "P144": "based on", "P170": "creator",
    "P50": "author", "P580": "start time", "P577": "publication date", "P571": "inception",
    "P131": "administrative area", "P17": "country", "P22": "father", "P25": "mother",
    "P582": "end time", "P291": "place of publication", "P805": "statement is about",
    "P1480": "circumstance",
}


def wiki_json(params, state, url=API_URL, reserve=0.0):
    """GET a Wikimedia JSON API endpoint within the remaining deadline."""
    state.check()
    timeout = min(CONFIG["http_timeout"], state.remaining() - reserve)
    if timeout <= 0:
        raise TimeoutError("Time reserved for the final answer.")
    response = requests.get(url,
        params={"format": "json", "formatversion": 2, **params},
        headers={"User-Agent": USER_AGENT}, timeout=timeout)
    state.check()
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise RuntimeError("Wikipedia: " + data["error"].get("info", str(data["error"])))
    return data


def article_sections(html):
    """Parse article HTML into a list of (section, text) pairs."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select("script, style, nav, .navbox, .vertical-navbox, "
                            ".reference, .reflist, .mw-editsection, .mw-references-wrap"):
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


def chunk_articles(articles):
    """Split articles into overlapping word passages."""
    size, overlap = CONFIG["chunk_words"], CONFIG["overlap_words"]
    if not 0 <= overlap < size:
        raise ValueError("overlap_words must be smaller than chunk_words.")
    passages = []
    for article in articles:
        for section, text in article["sections"]:
            if section.casefold() in {"references", "notes", "external links",
                                      "see also", "further reading"}:
                continue
            words = text.split()
            for start in range(0, len(words), size - overlap):
                passages.append({"title": article["title"], "url": article["url"],
                                 "section": section, "start": start,
                                 "text": " ".join(words[start:start + size])})
                if start + size >= len(words):
                    break
    return passages


def terms(text):
    return [w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in STOPWORDS]


def bm25(query, passages):
    """Score passages with BM25 and return positive scores in descending order."""
    docs = [Counter(terms(p["title"] + " " + p["section"] + " " + p["text"])) for p in passages]
    if not docs:
        return []
    lengths = [sum(d.values()) for d in docs]
    average = sum(lengths) / len(docs)
    if not average:
        return []
    df = Counter(w for d in docs for w in d)
    scored = []
    for p, d, length in zip(passages, docs, lengths):
        score = 0
        for w in set(terms(query)):
            tf = d[w]
            if tf:
                idf = math.log1p((len(docs) - df[w] + .5) / (df[w] + .5))
                score += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * length / average))
        if score > 0:
            scored.append({**p, "bm25_score": score})
    return sorted(scored, key=lambda p: p["bm25_score"], reverse=True)


def rerank(question, focus, candidates, state):
    """Score candidate passages with the cross-encoder reranker."""
    import torch

    if models.reranker_model is None:
        raise RuntimeError("Reranking is enabled but its model has not been loaded.")
    full_query = focus + "\n\n" + question_text(question)
    query_ids = models.reranker_tokenizer.encode(full_query, add_special_tokens=False)
    query_limit = min(CONFIG["reranker_query_tokens"],
                      models.reranker_model.config.max_position_embeddings // 2)
    query = models.reranker_tokenizer.decode(query_ids[:query_limit], skip_special_tokens=True)
    state.record(stage="rerank_input", query=query, shortened=len(query_ids) > query_limit)
    scores = []
    for start in range(0, len(candidates), 8):
        state.check()
        batch = candidates[start:start + 8]
        inputs = models.reranker_tokenizer(
            [query] * len(batch),
            [p["title"] + " / " + p["section"] + "\n" + p["text"] for p in batch],
            padding=True, truncation="only_second", return_tensors="pt",
        ).to(models.reranker_model.device)
        with torch.inference_mode():
            scores.extend(models.reranker_model(**inputs).logits.flatten().cpu().tolist())
        state.check()
    return sorted([{**p, "rerank_score": score} for p, score in zip(candidates, scores)],
                  key=lambda p: p["rerank_score"], reverse=True)


def rank_passages(question, query, focus, articles, state, round_number):
    """Select up to CONFIG['passages'] ranked passages with unique IDs."""
    candidates = bm25(focus + " " + query, chunk_articles(articles))[:CONFIG["bm25_candidates"]]
    ranked = rerank(question, focus, candidates, state) if CONFIG["rerank"] and candidates else candidates
    selected = []
    for passage in ranked:
        duplicate = any(
            passage["url"] == chosen["url"] and passage["section"] == chosen["section"]
            and abs(passage["start"] - chosen["start"]) < CONFIG["chunk_words"]
            for chosen in selected
        )
        if not duplicate:
            selected.append({**passage, "id": f"W{round_number}P{len(selected) + 1}"})
        if len(selected) == CONFIG["passages"]:
            break
    state.check()
    return selected


def fact_value(snak):
    item = snak.get("datavalue", {})
    value = item.get("value")
    if item.get("type") == "wikibase-entityid" and isinstance(value, dict):
        return value["id"]
    if item.get("type") == "time":
        match = re.match(r"([+-])(\d+)-(\d\d)-(\d\d)T", value["time"])
        if match is None or value["precision"] < 9:
            return None
        sign, year, month, day = match.groups()
        date = str(int(year))
        if value["precision"] >= 10 and month != "00":
            date += "-" + month
        if value["precision"] >= 11 and day != "00":
            date += "-" + day
        return date + (" BCE" if sign == "-" else "")
    if item.get("type") == "monolingualtext":
        return value["text"]
    return value if isinstance(value, str) else None


def linked_facts(qid, field, state):
    """Return formatted Wikidata facts for a supported field."""
    reserve = CONFIG["final_reserve_seconds"]
    entity = wiki_json({"action": "wbgetentities", "ids": qid, "props": "claims"},
                       state, url=WIKIDATA_API, reserve=reserve)["entities"][qid]
    facts, ids = [], set()
    for prop in FACT_FIELDS[field]:
        for claim in entity.get("claims", {}).get(prop, []):
            value = fact_value(claim["mainsnak"])
            if value is None or claim.get("rank") == "deprecated":
                continue
            qualifiers = []
            for key, snaks in claim.get("qualifiers", {}).items():
                if key in ("P580", "P582", "P291", "P805", "P1480"):
                    qualifiers.extend((FACT_LABELS[key], v) for snak in snaks
                                      if (v := fact_value(snak)) is not None)
            facts.append((FACT_LABELS[prop], value, qualifiers))
            ids.update(v for v in [value, *(v for _, v in qualifiers)] if re.fullmatch(r"Q\d+", v))
    labels = {}
    items = sorted(ids)
    for start in range(0, len(items), 50):
        entities = wiki_json({"action": "wbgetentities", "ids": "|".join(items[start:start + 50]),
                              "props": "labels|descriptions", "languages": "en"},
                             state, url=WIKIDATA_API, reserve=reserve)["entities"]
        for identifier, item in entities.items():
            name = item.get("labels", {}).get("en", {}).get("value")
            description = item.get("descriptions", {}).get("en", {}).get("value")
            if name:
                labels[identifier] = f"{name} ({description})" if description else name
    return [
        f"{label}: {labels.get(value, value)}" +
        (" [" + "; ".join(f"{k}: {labels.get(v, v)}" for k, v in qualifiers) + "]"
         if qualifiers else "")
        for label, value, qualifiers in facts
    ]


def offline_lookup(question, action, state, round_number, retriever):
    """Search the offline Wikipedia index with a planner action and return passages."""
    query, focus = action["query"], action["focus"]
    state.check()
    chunks = retriever.search(f"{focus} {query}".strip(), k=CONFIG["offline_passages"])
    state.check()
    passages = [
        {
            "id": f"W{round_number}P{i}",
            "title": chunk.title,
            "url": f"offline://{chunk.doc_id}",
            "section": "Offline",
            "start": i - 1,
            "text": chunk.text[:CONFIG["offline_max_chars"]],
        }
        for i, chunk in enumerate(chunks, 1)
    ]
    state.record(stage="offline_lookup", requested=query, focus=focus,
                 results=[chunk.chunk_id for chunk in chunks])
    return {"query": query, "focus": focus, "passages": passages, "facts": []}


def title_lookup(question, action, state, round_number):
    """Resolve a title or search, fetch matching articles, and return passages and facts."""
    query, focus, field = (action[key] for key in ("query", "focus", "field"))
    reserve = CONFIG["final_reserve_seconds"]
    params = {"action": "query", "list": "search", "srsearch": query, "srnamespace": 0,
              "srlimit": CONFIG["articles_per_search"], "srprop": ""}
    if "|" not in query and "\x1f" not in query:
        params.update(titles=query, redirects=1, prop="pageprops")
    result = wiki_json(params, state, reserve=reserve)["query"]
    page = next((p for p in result.get("pages", [])
                 if p.get("ns", 0) == 0 and "pageid" in p
                 and "disambiguation" not in p.get("pageprops", {})), None)
    hits = [page] if page else result.get("search", [])
    state.record(stage="entity_lookup", requested=query, resolved=page["title"] if page else None)
    articles = []
    for hit in hits:
        if state.remaining() <= reserve:
            break
        try:
            parsed = wiki_json({"action": "parse", "pageid": hit["pageid"], "prop": "text|properties",
                                "redirects": 1}, state, reserve=reserve)["parse"]
        except (requests.RequestException, TimeoutError, RuntimeError, ValueError) as exc:
            state.check()
            state.record(stage="article_unavailable", title=hit["title"], reason=str(exc))
            continue
        props = parsed.get("properties", [])
        if "disambiguation" in props or (isinstance(props, list) and
                                         any(p.get("name") == "disambiguation" for p in props)):
            continue
        articles.append({"title": parsed["title"], "url": f"https://en.wikipedia.org/?curid={parsed['pageid']}",
                         "sections": article_sections(parsed["text"])})
    passages = rank_passages(question, query, focus, articles, state, round_number)

    qid = page.get("pageprops", {}).get("wikibase_item") if page else None
    facts = []
    if qid and field in FACT_FIELDS and state.remaining() > reserve:
        state.record(stage="wikidata_lookup", wikidata_id=qid, field=field)
        try:
            facts = linked_facts(qid, field, state)
        except (requests.RequestException, TimeoutError, ValueError, RuntimeError, KeyError) as exc:
            state.check()
            state.record(stage="wikidata_unavailable", reason=str(exc))
        if facts:
            state.record(stage="wikidata", entity=page["title"], wikidata_id=qid, field=field, facts=facts)
            facts = [f"Wikidata for {page['title']} ({qid})", *facts]
    return {"query": query, "focus": focus, "passages": passages, "facts": facts}
