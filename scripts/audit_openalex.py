#!/usr/bin/env python3
"""Report citation and publication-time affiliation coverage without editing the catalog."""

from collections import defaultdict
from datetime import datetime, timezone
from itertools import batched
import json
from pathlib import Path
import time
import re
from urllib.parse import urlencode
from urllib.request import urlopen


def lookup_key(paper):
    if paper.get("openalex_id"):
        return "openalex", paper["openalex_id"]
    if paper.get("doi"):
        return "doi", paper["doi"].lower()
    if paper.get("arxiv_id"):
        arxiv = re.sub(r"v\d+$", "", paper["arxiv_id"])
        return "doi", "10.48550/arxiv." + arxiv.lower()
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


def normalized(title):
    return "".join(c for c in (title or "").casefold() if c.isalnum())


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


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "data/papers"
    papers = [p for path in sorted(data.glob("*.json")) for p in json.loads(path.read_text(encoding="utf-8"))]
    keys = {lookup_key(p) for p in papers} - {None}
    print(json.dumps(audit(papers, fetch_works(keys)), ensure_ascii=False, indent=2))
