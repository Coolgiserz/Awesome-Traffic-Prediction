"""Compare works with conservative identity checks and explainable review hints."""
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import re

from .identity import identifiers, normalize_title


def candidate_id(record):
    """A version-specific review key. A new DOI or revised title merits a fresh decision."""
    keys = identifiers(record)
    stable_key = next(iter(keys.items()), None)
    values = [stable_key, normalize_title(record["title"]), byline(record)]
    if not values[0]:
        values.extend([record.get("year"), record.get("url")])
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:24]


def byline(row):
    return tuple(normalize_title(a) for a in row.get("authors") or [])


def similarity(left, right):
    """Score only available signals. The result is never proof of identity."""
    a, b = normalize_title(left["title"]), normalize_title(right["title"])
    seq = SequenceMatcher(None, a, b, autojunk=False)
    if not a or not b or seq.quick_ratio() < 0.72:
        return None
    title = seq.ratio()
    if title < 0.72:
        return None
    signals = {"title": (50, title)}
    for field, weight in (("authors", 25), ("abstract", 15)):
        if not (left.get(field) and right.get(field)):
            continue

        def tokens(p):
            if field == "authors":
                return set(byline(p))
            return set(re.findall(r"\w+", p[field].casefold()))

        x, y = tokens(left), tokens(right)
        if x and y:
            signals[field] = (weight, len(x & y) / len(x | y))
    if left.get("year") and right.get("year"):
        signals["year"] = (5, max(0, 1 - abs(left["year"] - right["year"]) / 3))
    if left.get("short_name") and right.get("short_name"):
        signals["model"] = (5, float(normalize_title(left["short_name"]) == normalize_title(right["short_name"])))
    score = sum(w * value for w, value in signals.values()) / sum(w for w, value in signals.values())
    if score < .65 or (title < .86 and max(signals.get(k, (0, 0))[1] for k in ("authors", "abstract")) < .4):
        return None
    return {"score": round(score * 100, 1), "signals": {k: round(v, 3) for k, (_, v) in signals.items()}}


class Index:
    """One index for catalog records and another for this discovery batch."""
    def __init__(self, records=()):
        self.records = {}
        self.by_key = defaultdict(set)
        for record in records:
            self.add(record)

    def add(self, record):
        key = record["id"]
        self.records[key] = record
        for pair in identifiers(record).items():
            self.by_key[pair].add(key)

    def match(self, incoming, *, fuzzy=True):
        keys = identifiers(incoming)
        hits = set()
        for pair in keys.items():
            hits.update(self.by_key.get(pair, ()))
        if len(hits) > 1:
            return {"kind": "conflict", "targets": sorted(hits), "reason": "multiple_identifiers"}
        if hits:
            ref = self.records[next(iter(hits))]
            other = identifiers(ref)
            shared = sorted(k for k in keys if keys[k] == other.get(k))
            result = {"targets": [ref["id"]], "shared": shared}
            if normalize_title(incoming["title"]) != normalize_title(ref["title"]):
                return {**result, "kind": "conflict", "reason": "different_title"}
            if byline(ref) and byline(incoming) and byline(ref) != byline(incoming):
                return {**result, "kind": "conflict", "reason": "different_byline"}
            formal = keys.get("doi", "")
            if (formal and not formal.startswith("10.48550/arxiv.") and
                    (not other.get("doi") or other["doi"].startswith("10.48550/arxiv.")) and
                    (ref.get("venue_type") == "preprint" or "arxiv_id" in other)):
                return {**result, "kind": "upgrade", "reason": "publication_doi"}
            if any(keys[k] != other[k] for k in keys.keys() & other.keys()):
                return {**result, "kind": "conflict", "reason": "different_identifier"}
            return {**result, "kind": "duplicate"}
        if not fuzzy:
            return None
        best = None
        for ref in self.records.values():
            if normalize_title(incoming["title"]) == normalize_title(ref["title"]):
                return {"kind": "possible_version", "reason": "same_title", "targets": [ref["id"]]}
            hint = similarity(incoming, ref)
            if hint and (not best or hint["score"] > best["score"]):
                best = {**hint, "kind": "possible_version", "targets": [ref["id"]]}
        return best
