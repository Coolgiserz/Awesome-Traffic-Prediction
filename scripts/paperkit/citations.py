#!/usr/bin/env python3
"""Fetch, audit and snapshot OpenAlex citation and affiliation observations."""

from collections import defaultdict
from datetime import datetime, timezone
from itertools import batched
import json
import time
from urllib.parse import urlencode
from urllib.request import urlopen

from .identity import identifiers, normalize_title as normalized


def lookup_key(paper):
    keys = identifiers(paper)
    if "openalex_id" in keys:
        return "openalex", keys["openalex_id"]
    if doi := keys.get("doi") or paper.get("doi"):
        return "doi", doi.lower()
    if "arxiv_id" in keys:
        return "doi", "10.48550/arxiv." + keys["arxiv_id"]
    return None


def fetch_works(keys, interval=0.6):
    matches = defaultdict(list)
    for field in ("openalex", "doi"):
        for batch in batched(sorted(value for kind, value in keys if kind == field), 25):
            query = urlencode({
                "filter": field + ":" + "|".join(batch), "per_page": 100,
                "select": "id,doi,title,cited_by_count,authorships",
            })
            if matches:
                time.sleep(interval)
            with urlopen("https://api.openalex.org/works?" + query, timeout=30) as response:
                page = json.load(response)
            if page["meta"]["count"] > len(page["results"]):
                raise ValueError("Incomplete OpenAlex batch")
            for work in page["results"]:
                value = (work["id"].rsplit("/", 1)[-1] if field == "openalex"
                         else (work.get("doi") or "").lower().removeprefix("https://doi.org/"))
                matches[field, value].append(work)
    return matches


def audit(papers, matches):
    entries, unresolved = [], {}
    for paper in papers:
        key = lookup_key(paper)
        candidates = matches.get(key, [])
        if len(candidates) != 1:
            unresolved[paper["id"]] = ("no_identifier" if not key else
                                       "ambiguous" if candidates else "not_found")
            continue
        work = candidates[0]
        if normalized(work.get("title")) != normalized(paper["title"]):
            unresolved[paper["id"]] = "title_mismatch"
            continue
        # A partial response must not clear the previous byline or citation count.
        # An empty list of authorships and an explicit count of zero are valid.
        if not isinstance(work.get("authorships"), list) or work.get("cited_by_count") is None:
            unresolved[paper["id"]] = "incomplete_record"
            continue
        authors = []
        for row in work["authorships"]:
            author = row.get("author") or {}
            authors.append({
                "name": author.get("display_name") or row.get("raw_author_name"),
                "id": author.get("id"),
                "institutions": [{"id": i["id"], "name": i["display_name"],
                                  "type": i.get("type") or "unknown"}
                                 for i in row.get("institutions") or []],
            })
        entries.append({"id": paper["id"], "work": work["id"], "title": work["title"],
                        "cited_by_count": work["cited_by_count"], "authorships": authors})
    return {
        "source": "OpenAlex", "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "papers": len(papers), "matched": len(entries),
        "with_citations": sum(e["cited_by_count"] is not None for e in entries),
        "with_institutions": sum(any(a["institutions"] for a in e["authorships"]) for e in entries),
        "unresolved": unresolved, "entries": entries,
    }


def short_id(value):
    return value.rsplit("/", 1)[-1] if value else None


def snapshot(papers, report, previous):
    """Keep the actual date of older observations when a lookup is inconclusive."""
    date = report["retrieved_at"][:10]
    old = {e["id"]: e for e in previous.get("entries", [])}
    fresh = {e["id"]: e for e in report["entries"]}
    if not fresh or len(fresh) != len(report["entries"]) or report["source"] != "OpenAlex":
        raise ValueError("Empty or invalid OpenAlex report")
    if date < previous.get("retrieved_on", ""):
        raise ValueError("OpenAlex report predates the current snapshot")
    if fresh.keys() | report["unresolved"].keys() != {paper["id"] for paper in papers}:
        raise ValueError("OpenAlex report does not match the current catalog")
    institutions = {}
    entries = []
    for paper in papers:
        key = paper["id"]
        expected = identifiers(paper).get("openalex_id")
        work = fresh.get(key)
        if work:
            wid = short_id(work["work"])
            if (normalized(work["title"]) != normalized(paper["title"])
                    or expected and expected != wid):
                raise ValueError(f"Work identity changed for {key}")
            authors = []
            for author in work["authorships"]:
                ids = []
                for org in author["institutions"]:
                    iid = short_id(org["id"])
                    institutions[iid] = {"name": org["name"], "type": org["type"]}
                    ids.append(iid)
                if ids:
                    authors.append({"name": author["name"], "author_id": short_id(author["id"]),
                                    "institutions": sorted(set(ids))})
            entries.append({"id": key, "title": paper["title"], "openalex_id": wid,
                            "cited_by_count": work["cited_by_count"], "authorships": authors})
        elif key in old:
            prior = old[key]
            if (normalized(prior["title"]) != normalized(paper["title"])
                    or expected and expected != prior.get("openalex_id")):
                continue
            for row in prior.get("authorships", []):
                for iid in row["institutions"]:
                    institutions.setdefault(iid, previous["institutions"][iid])
            entries.append({"id": key, "title": paper["title"], "openalex_id": prior["openalex_id"],
                            "cited_by_count": prior["cited_by_count"], "authorships": prior.get("authorships", []),
                            "retrieved_on": prior.get("retrieved_on", previous["retrieved_on"])})
    return {"source": "OpenAlex", "retrieved_on": date, "count": len(entries),
            "institutions": dict(sorted(institutions.items())), "entries": entries}
