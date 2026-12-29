#!/usr/bin/env python3
"""Compatibility entry point for catalog enrichment with the repository snapshot."""
from pathlib import Path
import sys

if __package__:
    from .paperkit.__main__ import metadata
    from .paperkit.metadata import apply_changes, crossref, openalex, propose
else:
    from paperkit.__main__ import metadata
    from paperkit.metadata import apply_changes, crossref, openalex, propose


def _apply(record, row, today):
    """Compatibility with callers that already resolved a single work."""
    if not row["title"]:
        row["title"] = record["title"]
    resolved = {**record, "doi": record.get("doi") or row.get("doi")}
    changes, issues = propose(resolved, [row], today)
    if not issues and not record.get("doi") and row.get("doi"):
        changes["doi"] = {"value": row["doi"], "evidence": {
            "source": row["source"], "status": "matched", "url": row["url"], "checked_at": today}}
    if issues and not changes:
        return False
    apply_changes(record, changes, today)
    verification = record.setdefault("verification", {})
    verification.update(checked_at=today, metadata_source=row["source"])
    if not record.get("paper_url") and record.get("doi"):
        record["paper_url"] = "https://doi.org/" + record["doi"]
        verification["link_ok"] = None
        verification.pop("link_checked_at", None)
    return True


def apply_work(record, work, today):
    return _apply(record, openalex(work), today)


def apply_crossref(record, item, today):
    return _apply(record, crossref(item), today)


if __name__ == "__main__":
    raise SystemExit(metadata(sys.argv[1:], default_dir=Path("data/papers"), snapshot=Path("data/citations.json")))
