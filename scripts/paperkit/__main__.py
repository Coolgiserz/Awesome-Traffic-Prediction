"""Command line interface for local collections."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .identity import read_records
from .metadata import apply_changes, enrich, quality, FIELDS
from .search import HttpClient, parse_runtime, parse_response, SUPPORTED_SOURCES


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def metadata(argv, *, default_dir=None, snapshot=None):
    ap = argparse.ArgumentParser(description="Propose missing identifiers and authors. Dry run by default.")
    ap.add_argument("--data-dir", type=Path, required=not default_dir, default=default_dir)
    ap.add_argument("--year", type=int, action="append")
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--report-json", type=Path)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--offline", action="store_true", help="Use supplied snapshot only")
    ap.add_argument("--report", action="store_true", help="Print coverage only, without external requests")
    ap.add_argument("--today")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-requests", type=int, default=120)
    args = ap.parse_args(argv)
    records = read_records(args.data_dir)
    if args.report:
        report = quality([r for r in records if not args.year or r.get("year") in args.year], (*FIELDS, "code_url"))
        print(json.dumps(report["coverage"]))
    else:
        source = args.snapshot or (snapshot if args.data_dir == default_dir else None)
        client = None if args.offline else HttpClient(parse_runtime({"max_requests": args.max_requests}))
        report = enrich(records, snapshot=json.loads(source.read_text()) if source else None,
                        client=client, years=args.year, refresh=args.refresh, limit=args.limit, today=args.today)
        changes = report["changes"]
        print(f"Proposals for {len(changes)} records", dict(Counter(k for patch in changes.values() for k in patch)))
        print(f"{len(report['issues'])} findings, {len(report['errors'])} source errors")
        if args.apply:
            files = sorted(args.data_dir.glob("*.json")) if args.data_dir.is_dir() else [args.data_dir]
            for file in files:
                rows = json.loads(file.read_text(encoding="utf-8"))
                affected = [p for p in rows if p["id"] in changes]
                for p in affected:
                    apply_changes(p, changes[p["id"]], report["date"])
                if affected:
                    save(file, rows)
        elif not args.report_json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report_json:
        save(args.report_json, report)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="paperkit")
    parser.add_argument("command", choices=("parse", "discover", "enrich", "quality"))
    command = parser.parse_args(argv[:1]).command
    if command == "parse":
        ap = argparse.ArgumentParser(description="Normalize local JSON or Atom work responses")
        ap.add_argument("source", choices=SUPPORTED_SOURCES)
        ap.add_argument("files", type=Path, nargs="+")
        ap.add_argument("--out", type=Path, required=True)
        args = ap.parse_args(argv[1:])
        results = [asdict(p) for f in args.files for p in parse_response(args.source, f.read_text(encoding="utf-8"))]
        if not results:
            ap.error("No records with titles, URLs and publication years")
        save(args.out, results)
        return 0
    if command == "discover":
        from .discovery import main as discover
        return discover(argv[1:])
    if command == "enrich":
        return metadata(argv[1:])
    ap = argparse.ArgumentParser(description="Check coverage and possible key collisions offline")
    ap.add_argument("catalog", type=Path)
    ap.add_argument("--fields", nargs="+", default=FIELDS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv[1:])
    report = quality(read_records(args.catalog), args.fields)
    if args.out:
        save(args.out, report)
        print(json.dumps(report["coverage"]))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
