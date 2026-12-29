"""Portable research catalog utilities, with no network activity on import."""
from .identity import identifiers, normalize_arxiv, normalize_doi, normalize_openalex, normalize_title, read_records
from .matching import Index
from .metadata import enrich, quality
from .search import Paper, parse_response

__all__ = [
    "Index", "Paper", "enrich", "identifiers", "normalize_arxiv", "normalize_doi",
    "normalize_openalex", "normalize_title", "parse_response", "quality", "read_records",
]
