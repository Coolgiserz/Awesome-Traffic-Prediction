#!/usr/bin/env python3
"""Audit the catalog with PaperKit, writing JSON to stdout."""
import json
from pathlib import Path

if __package__:
    from .paperkit.citations import audit, fetch_works, lookup_key, normalized
else:
    from paperkit.citations import audit, fetch_works, lookup_key, normalized


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "data/papers"
    papers = [p for path in sorted(data.glob("*.json")) for p in json.loads(path.read_text(encoding="utf-8"))]
    keys = {lookup_key(p) for p in papers} - {None}
    print(json.dumps(audit(papers, fetch_works(keys)), ensure_ascii=False, indent=2))
