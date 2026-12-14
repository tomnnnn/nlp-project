"""Wikidata fact lookup for key relational fields."""
from __future__ import annotations

import re

from .wikipedia import WikipediaClient

__all__ = ["FACT_FIELDS", "FACT_LABELS", "WIKIDATA_API", "WikidataClient"]

WIKIDATA_API = "https://www.wikidata.org/w/api.php"

FACT_FIELDS = {
    "birth_place": ("P19",),
    "birth_date": ("P569",),
    "spouse": ("P26",),
    "director": ("P57",),
    "performer": ("P175",),
    "based_on": ("P144",),
    "release_date": ("P580", "P577", "P571"),
    "creator": ("P170", "P50"),
    "location": ("P131", "P17"),
    "parent": ("P22", "P25"),
}

FACT_LABELS = {
    "P19": "place of birth",
    "P569": "date of birth",
    "P26": "spouse",
    "P57": "director",
    "P175": "performer",
    "P144": "based on",
    "P170": "creator",
    "P50": "author",
    "P580": "start time",
    "P577": "publication date",
    "P571": "inception",
    "P131": "administrative area",
    "P17": "country",
    "P22": "father",
    "P25": "mother",
    "P582": "end time",
    "P291": "place of publication",
    "P805": "statement is about",
    "P1480": "circumstance",
}


def _fact_value(snak: dict):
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


class WikidataClient:
    """Look up a predefined set of facts for one entity."""

    def __init__(self, wikipedia: WikipediaClient | None = None):
        self.wikipedia = wikipedia or WikipediaClient()

    def get(self, params: dict, state, reserve: float) -> dict:
        return self.wikipedia.get(
            params, state, reserve=reserve, url=WIKIDATA_API
        )

    def linked_facts(self, qid: str, field: str, state) -> list[str]:
        """Return formatted facts for ``field`` on entity ``qid``."""
        from quiz import config

        # Keep the same reserve as the notebook for both entity fetches.
        reserve = config.CONFIG["final_reserve_seconds"]
        entity = self.get(
            {"action": "wbgetentities", "ids": qid, "props": "claims"},
            state,
            reserve,
        )["entities"][qid]
        facts, ids = [], set()
        for prop in FACT_FIELDS[field]:
            for claim in entity.get("claims", {}).get(prop, []):
                value = _fact_value(claim["mainsnak"])
                if value is None or claim.get("rank") == "deprecated":
                    continue
                qualifiers = []
                for key, snaks in claim.get("qualifiers", {}).items():
                    if key in ("P580", "P582", "P291", "P805", "P1480"):
                        qualifiers.extend(
                            (FACT_LABELS[key], known)
                            for snak in snaks
                            if (known := _fact_value(snak)) is not None
                        )
                facts.append((FACT_LABELS[prop], value, qualifiers))
                ids.update(
                    item
                    for item in [value, *(item for _, item in qualifiers)]
                    if re.fullmatch(r"Q\d+", item)
                )
        labels = {}
        items = sorted(ids)
        for start in range(0, len(items), 50):  # Wikibase permits 50 IDs per request.
            entities = self.get(
                {
                    "action": "wbgetentities",
                    "ids": "|".join(items[start : start + 50]),
                    "props": "labels|descriptions",
                    "languages": "en",
                },
                state,
                reserve,
            )["entities"]
            for identifier, item in entities.items():
                name = item.get("labels", {}).get("en", {}).get("value")
                description = item.get("descriptions", {}).get("en", {}).get("value")
                if name:
                    labels[identifier] = f"{name} ({description})" if description else name
        return [
            f"{label}: {labels.get(value, value)}"
            + (
                " [" + "; ".join(f"{key}: {labels.get(item, item)}" for key, item in qualifiers) + "]"
                if qualifiers
                else ""
            )
            for label, value, qualifiers in facts
        ]
