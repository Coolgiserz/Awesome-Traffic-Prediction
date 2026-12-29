"""Collect bibliographic evidence. A proposal can fill blanks, never replace a value."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from itertools import batched
import re
from urllib.parse import urlencode
from xml.etree.ElementTree import ParseError

from .identity import (IDENTIFIERS, arxiv_version, identifiers, normalize_arxiv, normalize_title,
                       normalize_doi, normalize_openalex)
from .search import crossref_authors, crossref_title, openalex_authors, parse_arxiv

FIELDS = (*IDENTIFIERS, "authors")
ERRORS = (OSError, ValueError, RuntimeError, ParseError, KeyError, TypeError, AttributeError)


def quality(records, fields=FIELDS):
    """Missing values are not negative findings. Keep per-year denominators."""
    fields = list(fields)

    def present(value):
        # An observed zero (e.g. cited_by_count) is a known value.
        return value is not None and (isinstance(value, (int, float)) or bool(value))

    def coverage(rows):
        return {"total": len(rows), **{key: sum(present(r.get(key)) for r in rows) for key in fields}}

    years = defaultdict(list)
    missing = {}
    identities = defaultdict(list)
    for r in records:
        years[str(r.get("year") or "unknown")].append(r)
        gaps = [k for k in fields if not present(r.get(k))]
        if gaps:
            missing[r["id"]] = gaps
        for key, value in {**identifiers(r), "title": normalize_title(r["title"])}.items():
            identities[key, value].append(r["id"])
    return {"coverage": coverage(records), "by_year": {y: coverage(rows) for y, rows in sorted(years.items())},
            "missing": missing, "collisions": [{"field": k, "value": v, "ids": ids}
                                              for (k, v), ids in identities.items() if len(ids) > 1]}


def crossref(item):
    doi = normalize_doi(item.get("DOI"))
    published = item.get("published-print") or item.get("published") or {}
    dates = published.get("date-parts") or [[]]
    return {"year": dates[0][0] if dates[0] else None, "venue": (item.get("container-title") or [""])[0],
            "title": crossref_title(item), "doi": doi, "authors": crossref_authors(item),
            "source": "crossref", "url": "https://doi.org/" + doi}


def openalex(work):
    wid = normalize_openalex(work.get("id"))
    doi = normalize_doi(work.get("doi"))
    return {"title": work.get("title"), "doi": doi, "openalex_id": wid,
            "authors": openalex_authors(work), "source": "openalex",
            "url": "https://openalex.org/" + wid if wid else "https://doi.org/" + doi}


def lookup(record, keys, client, errors):
    """Query authoritative IDs first, only falling back to a title search without an ID."""
    title = record["title"]
    doi, wid = keys.get("doi"), keys.get("openalex_id")
    rows = []
    if doi or not wid:
        endpoint = "https://api.crossref.org/works"
        url = endpoint + ("/" + doi if doi else "?" + urlencode({
            "query.title": title, "rows": 4, "select": "DOI,title,subtitle,author,container-title,type,published,published-print"}))
        try:
            data = client.fetch_json(url, source="crossref")["message"]
            matches = [crossref(x) for x in ([data] if doi else data["items"])]
            if not doi:
                matches = [x for x in matches if normalize_title(x["title"]) == normalize_title(title)]
            rows.extend(matches)
            if len(matches) == 1 and not doi:
                doi = matches[0]["doi"]
        except ERRORS as exc:
            errors.append({"id": record["id"], "source": "crossref", "error": str(exc)})
    endpoint = "https://api.openalex.org/works"
    query = urlencode({"filter": "title.search:" + title, "per_page": 4,
                       "select": "id,doi,title,publication_year,authorships"})
    url = endpoint + ("/" + wid if wid else "/https://doi.org/" + doi if doi else "?" + query)
    try:
        data = client.fetch_json(url, source="openalex")
        for work in [data] if wid or doi else data["results"]:
            if wid or doi or normalize_title(work.get("title")) == normalize_title(title):
                rows.append(openalex(work))
    except ERRORS as exc:
        errors.append({"id": record["id"], "source": "openalex", "error": str(exc)})
    return rows


def arxiv_records(ids, client, errors):
    entries = defaultdict(list)
    for batch in batched(ids, 40):
        url = "https://export.arxiv.org/api/query?" + urlencode({"id_list": ",".join(batch), "max_results": len(batch)})
        try:
            for p in parse_arxiv(client.fetch_text(url, source="arxiv")):
                version = arxiv_version(p.url)
                key = version if version in batch else p.arxiv_id
                if key in batch:
                    entries[key].append({"title": p.title, "arxiv_id": p.arxiv_id, "doi": p.doi,
                        "authors": p.authors, "source": "arxiv", "url": "https://arxiv.org/abs/" + version})
        except ERRORS as exc:
            errors.append({"ids": batch, "source": "arxiv", "error": str(exc)})
    return entries


def propose(record, rows, today, *, observation=None):
    """Return changes and review findings without mutating the supplied record."""
    changes, issues = {}, []
    keys = identifiers(record)
    title = normalize_title(record["title"])

    def flag(reason, **details):
        issues.append({"id": record["id"], "reason": reason, **details})

    def offer(field, value, source, url, checked=today):
        if value and not record.get(field) and not record.get("field_evidence", {}).get(field):
            changes[field] = {"value": value, "evidence": {
                "source": source, "url": url, "status": "matched", "checked_at": checked}}

    linked = identifiers({"url": record.get("paper_url") or record.get("url")})
    for k, v in linked.items():
        if k in keys and v != keys[k]:
            flag("link_identifier_conflict", field=k, current=keys[k], link=v)
            return {}, issues
    if observation:
        wid = normalize_openalex(observation.get("openalex_id"))
        if (not wid or normalize_title(observation["title"]) != title
                or keys.get("openalex_id", wid) != wid):
            flag("snapshot_conflict")
            return {}, issues
        keys["openalex_id"] = wid
        offer("openalex_id", wid, "openalex", "https://openalex.org/" + wid, observation["retrieved_on"])

    if not rows:
        return changes, issues
    if not title or any(normalize_title(r.get("title")) != title for r in rows):
        flag("title_conflict", candidates=[r["title"] for r in rows])
        return changes, issues
    if len({r["source"] for r in rows}) < len(rows):
        flag("ambiguous_lookup", candidates=[r["url"] for r in rows])
        return changes, issues
    for field in IDENTIFIERS:
        values = {r[field] for r in rows if r.get(field)}
        if field in keys:
            values.add(keys[field])
        if len(values) > 1:
            flag("identifier_conflict", field=field, values=sorted(values))
            return changes, issues

    # A title alone (even an exact one) is not an identifier. A new DOI
    # must agree across providers and the byline must agree as well.
    anchored = [r for r in rows if any(r.get(k) == v for k, v in keys.items())]
    bylines = {tuple(normalize_title(a) for a in r["authors"]) for r in rows if r.get("authors")}
    if record.get("authors"):
        bylines.add(tuple(normalize_title(a) for a in record["authors"]))
    if not anchored and not (len(rows) >= 2 and all(r.get("doi") and r.get("authors") for r in rows)
                             and len(bylines) == 1 and not keys):
        flag("unconfirmed_identity", candidates=[r["url"] for r in rows])
        return changes, issues
    if not keys and any(r.get("year") and record.get("year") and abs(r["year"] - record["year"]) > 2 for r in rows):
        flag("publication_year_conflict", candidates=[r["url"] for r in rows])
        return changes, issues
    if len(bylines) > 1:
        flag("byline_conflict", candidates=[{"source": r["source"], "authors": r["authors"]} for r in rows])
    for row in rows:
        if row.get("year") and record.get("year") and row["year"] != record.get("year"):
            flag("publication_year", current=record.get("year"), year=row["year"], venue=row.get("venue"),
                 url=row["url"])
        if anchored and row not in anchored:
            continue
        source, url = row["source"], row["url"]
        if source == "openalex" and not row.get("openalex_id") and not row.get("doi"):
            flag("incomplete_record", source=source)
            continue
        if source == "arxiv" and row.get("doi") and not record.get("doi"):
            flag("possible_publication", doi=row["doi"])
        for field in FIELDS:
            if field == "authors" and (len(bylines) > 1 or not all(row.get("authors") or [])):
                continue
            if field == "doi" and source == "arxiv":
                continue
            if field == "doi" and record.get("venue_type") == "preprint" and not keys.get("doi"):
                if row.get("doi"):
                    flag("possible_publication", doi=row["doi"])
                continue
            if field not in changes:
                offer(field, row.get(field), source, url)
    return changes, issues


def apply_changes(record, changes, today):
    for field in changes:
        if field not in FIELDS or record.get(field) or field in record.get("field_evidence", {}):
            raise ValueError(f"Refusing to replace {record['id']}.{field}")
    for field, change in changes.items():
        record[field] = change["value"]
        record.setdefault("field_evidence", {})[field] = change["evidence"]
    if changes and "updated_at" in record:
        record["updated_at"] = today


def enrich(records, *, snapshot=None, client=None, limit=0, refresh=False, today=None, years=None):
    """Plan a batch. No client means offline. Do not consume incomplete affiliation bylines."""
    today = today or datetime.now(timezone.utc).date().isoformat()
    observations = {}
    for item in (snapshot or {}).get("entries", []):
        if item["id"] in observations or snapshot.get("source") != "OpenAlex":
            raise ValueError("Unexpected or duplicate snapshot entry")
        observations[item["id"]] = {"retrieved_on": snapshot["retrieved_on"], **item}
    selected = [p for p in records if not years or p.get("year") in years]

    def incomplete(p):
        keys = identifiers(p)
        return (not p.get("authors") or not keys or any(not p.get(k) for k in keys)
                or ("doi" in keys and "openalex_id" not in keys and p["id"] not in observations))

    targets = [p for p in selected if refresh or incomplete(p)]
    targets = targets[:limit or None] if client else []
    target_ids = {p["id"] for p in targets}
    errors, issues, changes = [], [], {}

    def query_id(p):
        base = identifiers(p).get("arxiv_id")
        version = arxiv_version(p.get("arxiv_id"))
        link = arxiv_version(p.get("paper_url") or p.get("url"))
        if version and re.search(r"v\d+$", version):
            return version
        return link if link and normalize_arxiv(link) == base else base

    ids = [query_id(p) for p in targets]
    arxiv = arxiv_records(dict.fromkeys(filter(None, ids)), client, errors)
    owners = defaultdict(set)
    for p in records:
        for key in identifiers(p).items():
            owners[key].add(p["id"])
    for p in selected:
        pid = p["id"]
        rows = []
        if pid in target_ids:
            keys = identifiers(p)
            if keys.get("arxiv_id"):
                rows = arxiv[query_id(p)]
            else:
                rows = lookup(p, keys, client, errors)
            if not rows:
                issues.append({"id": pid, "reason": "unresolved"})
        proposal, alerts = propose(p, rows, today, observation=observations.get(pid))
        issues.extend(alerts)
        if proposal:
            changes[pid] = proposal
            for field in proposal.keys() & set(IDENTIFIERS):
                owners[field, proposal[field]["value"]].add(pid)
    for (field, value), matched in owners.items():
        if len(matched) > 1:
            issues.append({"reason": "identity_collision", "field": field, "value": value, "ids": sorted(matched)})
            for pid in matched:
                changes.pop(pid, None)
    return {"date": today, "changes": changes, "issues": issues, "errors": errors}
