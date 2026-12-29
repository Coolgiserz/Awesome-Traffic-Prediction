"""Rank, reconcile and queue candidates. No operation writes to the published catalog."""
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from xml.etree.ElementTree import ParseError

from .identity import identifiers, read_records, normalize_title
from .matching import Index, candidate_id
from .search import (HttpClient, Paper, apply_runtime_overrides, build_legacy_config, load_config,
                     parse_args, run_source_search, score_papers, search_openalex)


def collect(cfg, client, *, seeds=(), pages=4, offset=0):
    papers, errors = [], []

    def run(source, query, fetch):
        try:
            papers.extend(fetch())
        except (OSError, RuntimeError, ValueError, ParseError, TypeError, KeyError, AttributeError) as exc:
            errors.append({"source": source, "query": query, "error": str(exc)})

    if seeds and "openalex" in cfg.sources:
        run("openalex", "citations", lambda: search_openalex(
            "", cfg.year_from, cfg.year_to, cfg.limit_per_query, client, seeds))
    for query in cfg.queries:
        for source in cfg.sources:
            run(source, query, lambda: run_source_search(
                source, query, cfg.year_from, cfg.year_to, cfg.limit_per_query, client, pages, offset))
    return papers, errors


def reconcile(papers, cfg, catalog=(), decisions=()):
    """Return a review queue and per-candidate audit trail. Apply limits last."""
    published, batch = Index(catalog), Index()
    previous = {item["candidate_id"]: item for item in decisions}
    results, excluded = [], []
    rows = score_papers(papers, cfg)
    for row in rows:
        item = asdict(row["paper"])
        link = urlsplit(item["url"])
        if (link.scheme not in ("http", "https") or not link.netloc or re.search(r"\s", item["url"])
                or not normalize_title(item["title"])):
            excluded.append({"title": item["title"], "kind": "invalid"})
            continue
        item.update(identifiers(item))
        key = candidate_id(item)
        item["id"] = key
        decision = previous.get(key, {})
        if decision.get("decision") == "reject":
            excluded.append({"id": key, "kind": "rejected", "reason": decision["reason"]})
            continue
        match = published.match(item)
        if match and match["kind"] == "duplicate":
            excluded.append({"id": key, **match})
            continue
        other = batch.match(item)
        if other and other["kind"] == "duplicate":
            target = batch.records[other["targets"][0]]
            if item["source"] not in target["sources"]:
                target["sources"].append(item["source"])
            target["cites"] = sorted(set(target["cites"] + item["cites"]))
            for field in ("openalex_id", "arxiv_id", "doi", "authors"):
                if not target[field] and item[field]:
                    target[field] = item[field]
            batch.add(target)
            excluded.append({"id": key, **other, "kind": "repeated_result"})
            continue
        if key in batch.records:
            # No external identifiers, but an identical source URL and byline.
            if other and other["kind"] == "conflict":
                batch.records[key]["match"] = {"kind": "conflict", "reason": other["reason"]}
            excluded.append({"id": key, "kind": "repeated_result"})
            continue
        item["match"] = match or other or {"kind": "new"}
        if not match and other:
            item["match"]["within_batch"] = True
        item["score"] = row["score"]
        item["matched_rules"] = row["matched_rules"]
        item["sources"] = [item["source"]]
        if decision:
            item["previous_decision"] = decision["decision"]
        batch.add(item)
        results.append(item)
    # Conflicts and upgrades have their own review section. They never displace a new work.
    new = [p for p in results if p["match"]["kind"] == "new"][:cfg.output_limit]
    review = [p for p in results if p["match"]["kind"] != "new"]
    selected = {p["id"] for p in new + review}
    for p in review:
        if p["match"].get("within_batch"):
            for key in p["match"]["targets"]:
                if key not in selected:
                    review.append(batch.records[key])
                    selected.add(key)
    queue = [{k: v for k, v in item.items() if k != "abstract"} for item in new + review]
    return {"candidates": queue, "excluded": excluded, "totals": {
        "retrieved": len(papers), "outside_rules": len(papers) - len(rows),
        "eligible": len(results), "queued": len(queue),
        **Counter(item["kind"] for item in excluded)}}


def markdown(items):
    def clean(s):
        return re.sub(r"[\[\]<>]", "", " ".join(s.split()))
    lines = []
    new = [item for item in items if item["match"]["kind"] == "new"]
    for i, item in enumerate(new, 1):
        url = item["url"].replace("(", "%28").replace(")", "%29")
        title, venue = clean(item["title"]), clean(item["venue"])
        lines.append(f"{i}. [{venue} {item['year']}] {title} [[paper]]({url})")
    if len(new) != len(items):
        lines.extend(["", "## Check possible versions and conflicts", ""])
        for item in items:
            match = item["match"]
            if match["kind"] != "new":
                reason = match.get("reason", match["kind"])
                lines.append(f"- {clean(item['title'])} ({reason}) · {', '.join(match.get('targets', []))}")
    return "\n".join(lines) + ("\n" if lines else "")


def citation_seeds(catalog, cfg):
    def field(record, path):
        for segment in path.split("."):
            if not isinstance(record, dict):
                return None
            record = record.get(segment)
        return record

    matches = [identifiers(r).get("openalex_id") for r in catalog
               if all(field(r, path) == value for path, value in cfg.seed_filter.items())]
    return tuple(dict.fromkeys(filter(None, matches)))[:cfg.citation_seeds]


def main(argv=None, defaults=None):
    args = parse_args(argv, defaults)
    year = datetime.now(timezone.utc).year
    cfg = load_config(args.config, year) if args.config else build_legacy_config(args, year)
    cfg = apply_runtime_overrides(cfg, args)
    catalog = read_records(args.catalog) if args.catalog else []
    decisions = json.loads(args.decisions.read_text(encoding="utf-8")) if args.decisions else []
    seeds = citation_seeds(catalog, cfg)
    if args.input:
        client = None
        papers = [Paper(**p) for p in json.loads(args.input.read_text(encoding="utf-8"))]
        errors = []
    else:
        client = HttpClient(cfg.runtime)
        papers, errors = collect(cfg, client, seeds=seeds, pages=args.arxiv_max_pages or 4, offset=args.arxiv_start_offset)
    for err in errors:
        print(f"WARN: {err}", file=sys.stderr)
    if errors and not papers:
        print("No usable response. Retaining the previous queue.", file=sys.stderr)
        return 1
    report = reconcile(papers, cfg, catalog, decisions)
    report.update(source_errors=errors, seeds=seeds,
                  runtime={"requests_made": client.requests_made, "cache_hits": client.cache_hits} if client else {})
    for file, value in ((args.report_json, report), (args.candidates, report["candidates"])):
        if file:
            Path(file).parent.mkdir(parents=True, exist_ok=True)
            Path(file).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = markdown(report["candidates"])
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(report["totals"])
    else:
        print(md, end="")
    return 0
