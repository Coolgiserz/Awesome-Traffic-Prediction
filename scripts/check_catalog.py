#!/usr/bin/env python3
"""Validate the catalog, its foreign keys and both complete annual lists offline."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
import re
from urllib.parse import urlsplit

import jsonschema

if __package__:
    from .paperkit import identifiers, quality
else:
    from paperkit import identifiers, quality

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_records(root: Path, files: list[Path], schema_name: str) -> dict[str, dict]:
    schema = read(root / "data/schema" / f"{schema_name}.schema.json")
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    records = {}
    for path in files:
        entries = read(path)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{path}: expected a nonempty list")
        for item in entries:
            validator.validate(item)
            key = item["id"]
            if key in records:
                raise ValueError(f"{path}: duplicate {key}")
            if schema_name == "paper" and str(item["year"]) != path.stem:
                raise ValueError(f"{path}: {key} filed under the wrong year")
            records[key] = item
    if not records:
        raise ValueError(f"No {schema_name} records")
    return records


def check_paper(p: dict, venues: dict, datasets: dict) -> None:
    key = p["id"]
    declared = identifiers(p)
    for field, value in identifiers({"url": p.get("paper_url")}).items():
        if declared.get(field) != value:
            raise ValueError(f"{key}: {field} contradicts paper URL")
    for field, evidence in p.get("field_evidence", {}).items():
        if evidence["status"] in {"verified", "matched"} and (not p.get(field) or not evidence.get("url")):
            raise ValueError(f"{key}: missing {field} value or evidence URL")
    if p.get("venue_id") not in venues:
        raise ValueError(f"{key}: unknown venue {p.get('venue_id')}")
    unknown = set(p.get("datasets", [])) - datasets.keys()
    if unknown:
        raise ValueError(f"{key}: unknown datasets {sorted(unknown)}")
    if (p.get("impact") or {}).get("tier") == "landmark":
        if not all(p.get(k) for k in ("short_name", "datasets")) or not all(
            p["impact"].get(k) for k in ("track", "role", "role_zh")
        ):
            raise ValueError(f"{key}: incomplete landmark metadata")
        if p["impact"]["track"] not in {"early_deep", "graph_basics", "adaptive_graph", "transformer", "foundation_model"}:
            raise ValueError(f"{key}: unknown landmark track")
    if p["year"] in (p.get("alt_years") or []):
        raise ValueError(f"{key}: publication year repeated in alt_years")
    verification = p.get("verification") or {}
    if verification.get("link_ok") is not None and not verification.get("link_checked_at"):
        raise ValueError(f"{key}: link status needs an independent check date")
    if p.get("status") == "dead_link" and verification.get("link_ok"):
        raise ValueError(f"{key}: contradictory link status")
    urls = {link["url"] for link in p.get("code_links", [])}
    if p.get("code_url"):
        urls.add(p["code_url"])
    for url in urls:
        parts = urlsplit(url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or url == p["paper_url"] or parts.path.lower().endswith(".pdf")
                or parts.hostname in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}):
            raise ValueError(f"{key}: paper link in code field: {url}")


def check_coverage(text: str, papers: dict[str, dict]) -> None:
    """Compare identities and year buckets, so a substitution cannot preserve coverage."""
    start, end = "<!-- START AUTO RECENT PAPERS -->", "<!-- END AUTO RECENT PAPERS -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError("Missing or repeated annual list markers")
    block = text.split(start, 1)[1].split(end, 1)[0]
    year = None
    seen = set()
    for line in block.splitlines():
        if not line.strip():
            continue
        if m := re.fullmatch(r"#### (\d{4})", line):
            year = int(m[1])
            continue
        m = re.match(r"^\d+\. \[.+? (\d{4})\] (.+?) \[\[paper\]\]\((\S+)\)", line)
        if not m or int(m[1]) != year:
            raise ValueError(f"Malformed or misplaced annual entry: {line}")
        item = (year, m[2], m[3])
        if item in seen:
            raise ValueError(f"Duplicate annual entry: {item}")
        seen.add(item)
    expected = {(p["year"], p["title"], p["paper_url"]) for p in papers.values()}
    if len(expected) != len(papers) or seen != expected:
        raise ValueError(f"Annual list mismatch: missing={expected - seen}, extra={seen - expected}")


def report_changes(ref: str, papers: dict[str, dict]) -> None:
    """Report removals even when a contributor also regenerated both lists."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True)

    files = git("ls-tree", "-r", "--name-only", ref, "--", "data/papers").splitlines()
    prior = {p["id"] for f in files if f.endswith(".json") for p in json.loads(git("show", f"{ref}:{f}"))}
    added, removed = papers.keys() - prior, prior - papers.keys()
    print(f"Catalog changes: {len(prior)} → {len(papers)} papers. Added {len(added)}, removed {len(removed)}.")
    for key in sorted(removed):
        print(f"- Removed ID `{key}`")


def check_reviews(root, papers):
    for name, path, field in (
        ("decisions", root / "updates/reviews/decisions.json", "candidate_id"),
        ("candidates", root / "updates/candidates/pending.json", "id"),
    ):
        if not path.exists() and name == "candidates":
            continue
        rows = read(path)
        schema = read(root / f"data/schema/{name}.schema.json")
        jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(rows)
        ids = {item[field] for item in rows}
        if len(ids) != len(rows):
            raise ValueError(f"Duplicate {name} key")
        for row in rows:
            if name == "decisions" and row.get("paper_id") and row["paper_id"] not in papers:
                raise ValueError("Unknown review target " + row["paper_id"])
            match = row.get("match", {})
            allowed = ids if match.get("within_batch") else papers.keys()
            if set(match.get("targets", [])) - allowed:
                raise ValueError("Unknown match target " + row[field])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", help="Print added and removed paper counts against a local Git ref")
    parser.add_argument("--quality", type=Path, help="Write offline field coverage and collision report")
    args = parser.parse_args()
    data = ROOT / "data"
    resources = {}
    for kind in ("venue", "dataset", "toolkit", "research-group"):
        resources[kind] = check_records(ROOT, [data / f"{kind}s.json"], kind)
    for dataset in resources["dataset"].values():
        if path := dataset.get("local_doc"):
            if not (ROOT / path).is_file():
                raise ValueError(f"Missing dataset guide: {path}")
    papers = check_records(ROOT, sorted((data / "papers").glob("*.json")), "paper")
    for p in papers.values():
        check_paper(p, resources["venue"], resources["dataset"])
    snapshot = read(data / "citations.json")
    jsonschema.Draft202012Validator(read(data / "schema/citations.schema.json"),
                                   format_checker=jsonschema.FormatChecker()).validate(snapshot)
    cited = {entry["id"] for entry in snapshot["entries"]}
    if len(cited) != len(snapshot["entries"]) or cited - papers.keys() or not snapshot["retrieved_on"]:
        raise ValueError("Invalid citation snapshot date or paper references")
    if snapshot["count"] != len(cited):
        raise ValueError("Incorrect citation snapshot size")
    if len({entry["openalex_id"] for entry in snapshot["entries"]}) != len(cited):
        raise ValueError("Duplicate OpenAlex work in citation snapshot")
    for entry in snapshot["entries"]:
        paper = papers[entry["id"]]
        if paper.get("openalex_id") and paper["openalex_id"] != entry["openalex_id"]:
            raise ValueError(f"Different OpenAlex work for {paper['id']}")
        if entry.get("retrieved_on", snapshot["retrieved_on"]) > snapshot["retrieved_on"]:
            raise ValueError(f"Observation newer than snapshot for {paper['id']}")
        for author in entry["authorships"]:
            if set(author["institutions"]) - snapshot["institutions"].keys():
                raise ValueError(f"Unknown institution for {paper['id']}")
    check_reviews(ROOT, papers)
    report = quality(list(papers.values()), ["authors", "doi", "arxiv_id", "openalex_id", "method_tags",
                                               "keywords", "datasets", "code_url", "direction_tags"])
    report["coverage"]["citations"] = sum(e["cited_by_count"] is not None for e in snapshot["entries"])
    report["coverage"]["institutions"] = sum(bool(e["authorships"]) for e in snapshot["entries"])
    if args.quality:
        args.quality.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Coverage", report["coverage"])
    for group in report["collisions"]:
        if group["field"] == "title":
            print("[WARN] Check similar titles", group["ids"])
        else:
            raise ValueError(f"Duplicate identifier: {group}")
    for file in ("README.md", "README.zh.md"):
        check_coverage((ROOT / file).read_text(encoding="utf-8"), papers)
    if args.compare:
        report_changes(args.compare, papers)
    print(f"[OK] {len(papers)} papers matched in both annual lists; schemas and references valid.")


if __name__ == "__main__":
    main()
