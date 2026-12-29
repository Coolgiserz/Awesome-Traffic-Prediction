#!/usr/bin/env python3
"""Build a reviewable, offline citation and authorship snapshot from the OpenAlex audit."""

import argparse
import json
from pathlib import Path

if __package__:
    from .paperkit.citations import audit, fetch_works, lookup_key, snapshot
else:
    from paperkit.citations import audit, fetch_works, lookup_key, snapshot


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
