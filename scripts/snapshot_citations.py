#!/usr/bin/env python3
"""Build a reviewable, offline citation and authorship snapshot from the OpenAlex audit."""

import argparse
import json
from pathlib import Path

if __package__:
    from .audit_openalex import audit, fetch_works, lookup_key, normalized
else:
    from audit_openalex import audit, fetch_works, lookup_key, normalized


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
        work = fresh.get(key)
        if work:
            wid = short_id(work["work"])
            if (normalized(work["title"]) != normalized(paper["title"])
                    or paper.get("openalex_id") and paper["openalex_id"] != wid):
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
                    or paper.get("openalex_id") and paper["openalex_id"] != prior.get("openalex_id")):
                continue
            for row in prior.get("authorships", []):
                for iid in row["institutions"]:
                    institutions.setdefault(iid, previous["institutions"][iid])
            entries.append({"id": key, "title": paper["title"], "openalex_id": prior["openalex_id"],
                            "cited_by_count": prior["cited_by_count"], "authorships": prior.get("authorships", []),
                            "retrieved_on": prior.get("retrieved_on", previous["retrieved_on"])})
    return {"source": "OpenAlex", "retrieved_on": date, "count": len(entries),
            "institutions": dict(sorted(institutions.items())), "entries": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/papers"))
    parser.add_argument("--out", type=Path, default=Path("data/citations.json"))
    parser.add_argument("--report", type=Path, help="Reuse an audit produced from this checkout")
    parser.add_argument("--interval", type=float, default=0.6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    papers = [p for path in sorted(args.data_dir.glob("*.json")) for p in json.loads(path.read_text(encoding="utf-8"))]
    if args.report:
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = audit(papers, fetch_works({lookup_key(p) for p in papers} - {None}, args.interval))
    previous = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    data = snapshot(papers, report, previous)
    print(f"{report['matched']} matched, {len(report['unresolved'])} unresolved, "
          f"{len(data['institutions'])} distinct institutions")
    if not args.dry_run:
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
