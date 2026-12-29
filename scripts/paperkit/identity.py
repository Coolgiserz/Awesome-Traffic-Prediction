"""Canonical publication keys. Never use a title as proof of identity."""
from __future__ import annotations

import json
from pathlib import Path
import re
from unicodedata import normalize
from urllib.parse import unquote, urlsplit

IDENTIFIERS = ("doi", "arxiv_id", "openalex_id")
ARXIV = r"(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?"


def normalize_title(title: str) -> str:
    return "".join(c for c in normalize("NFKC", title or "").casefold() if c.isalnum())


def normalize_doi(value: str) -> str:
    text = (value or "").strip()
    if text.startswith(("https://", "http://")):
        text = urlsplit(text).path
    # Preserve legal punctuation, including balanced parentheses in older DOIs.
    match = re.search(r"(?:^|/|doi:\s*)(10\.\d{4,9}/[^\s?#]+)$", unquote(text), re.I)
    return match[1].casefold() if match else ""


def arxiv_version(value: str) -> str:
    """Pinned query key. Use normalize_arxiv for identity comparisons."""
    text = (value or "").strip().lower()
    if text.startswith(("https://", "http://")):
        url = urlsplit(text)
        if url.hostname not in ("arxiv.org", "www.arxiv.org", "export.arxiv.org", "doi.org"):
            return ""
        text = url.path.lstrip("/")
    text = re.sub(r"^(?:abs/|pdf/|arxiv:\s*|10\.48550/arxiv\.)", "", text).removesuffix(".pdf")
    return text if re.fullmatch(ARXIV, text) else ""


def normalize_arxiv(value: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_version(value))


def normalize_openalex(value: str) -> str:
    text = re.sub(r"^https?://openalex.org/", "", (value or "").strip(), flags=re.I).upper()
    return text if re.fullmatch("W[0-9]+", text) else ""


def identifiers(record: dict) -> dict[str, str]:
    url = record.get("paper_url") or record.get("url") or ""
    doi = normalize_doi(record.get("doi")) or normalize_doi(url)
    arxiv = normalize_arxiv(record.get("arxiv_id")) or normalize_arxiv(url) or normalize_arxiv(doi)
    work = normalize_openalex(record.get("openalex_id")) or normalize_openalex(url)
    return {k: v for k, v in zip(IDENTIFIERS, (doi, arxiv, work)) if v}


def read_records(path: Path) -> list[dict]:
    """A flat array or a directory of JSON arrays. File names are unrestricted."""
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    records = []
    seen = set()
    if not files:
        raise ValueError(f"No catalog files in {path}")
    for file in files:
        rows = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"Expected a JSON array in {file}")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Expected a record object in {file}")
            key, title = row.get("id"), row.get("title")
            if (not isinstance(key, str) or not key.strip() or key in seen
                    or not isinstance(title, str) or not title.strip()):
                raise ValueError(f"Missing title or missing/duplicate ID {key!r} in {file}")
            seen.add(key)
            records.append(row)
    return records
