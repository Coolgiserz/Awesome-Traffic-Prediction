"""Synthetic, offline fixtures. Only the last test uses the traffic-specific policy."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jsonschema

from scripts.paperkit import identifiers, normalize_title, read_records
from scripts.paperkit.citations import lookup_key
from scripts.paperkit.discovery import collect, citation_seeds, reconcile, markdown
from scripts.paperkit.matching import candidate_id, Index
from scripts.paperkit.metadata import apply_changes, enrich, propose, quality
from scripts.paperkit.search import Paper, load_config, parse_response

ROOT = Path(__file__).resolve().parents[2]
TITLE = "Light curves of transiting exoplanets"
RECORD = dict(id="observations", title=TITLE, year=2025, doi="10.1234/study")
PAPER = Paper(TITLE, 2025, "Example", "https://doi.org/10.1234/study", "openalex",
              RECORD["doi"], "Example abstract", authors=["A. Researcher"])
FEED = f"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
 <title>{TITLE}</title><id>http://arxiv.org/abs/2501.12345v2</id><published>2025-02-01</published>
 <author><name>A. Researcher</name></author><author><name>B. Researcher</name></author>
 </entry></feed>"""


class ParserTests(unittest.TestCase):
    def test_keys_and_punctuation(self):
        self.assertEqual(identifiers({"url": "https://publisher.example/doi/abs/10.1234%2F(X)?lang=en"}),
                         {"doi": "10.1234/(x)"})
        for address in ("https://arxiv.org/pdf/2501.12345v2.pdf", "https://doi.org/10.48550/arXiv.2501.12345"):
            self.assertEqual(identifiers({"url": address})["arxiv_id"], "2501.12345")
        self.assertEqual(identifiers({"url": "https://openalex.org/W99"}), {"openalex_id": "W99"})
        self.assertEqual(normalize_title("光谱—Ａ"), normalize_title("光谱 a"))
        self.assertNotEqual(normalize_title("光谱"), normalize_title("星系"))

    def test_saved_api_responses(self):
        arxiv, = parse_response("arxiv", FEED)
        self.assertEqual(arxiv.authors, ["A. Researcher", "B. Researcher"])
        self.assertEqual(arxiv.arxiv_id, "2501.12345")
        alex, = parse_response("openalex", json.dumps({"results": [{
            "title": TITLE, "id": "https://openalex.org/W99", "publication_year": 2025,
            "authorships": [{"author": {"display_name": "A"}}],
            "abstract_inverted_index": {"curve": [1], "Light": [0]}}]}))
        self.assertEqual((alex.openalex_id, alex.authors, alex.abstract), ("W99", ["A"], "Light curve"))
        ref, = parse_response("crossref", json.dumps({"message": {"title": ["<i>Stellar</i>"],
            "subtitle": ["A study"], "published-print": {"date-parts": [[2023]]},
            "published-online": {"date-parts": [[2022]]}, "DOI": "10.1234/Case"}}))
        self.assertEqual((ref.title, ref.year, ref.doi), ("Stellar: A study", 2023, "10.1234/case"))
        sem, = parse_response("semantic_scholar", json.dumps({"data": [{
            "title": TITLE, "year": 2025, "externalIds": {"DOI": "10.1234/case", "ArXiv": "2501.12345v1"}}]}))
        self.assertEqual(sem.arxiv_id, arxiv.arxiv_id)

    def test_flat_catalog(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "astronomy.json"
            path.write_text(json.dumps([RECORD]))
            self.assertEqual(read_records(path), read_records(Path(tmp)))
            for invalid in (RECORD, None, dict(RECORD, id=2), dict(RECORD, id="other", title="  ")):
                path.write_text(json.dumps([RECORD, invalid]))
                with self.assertRaises(ValueError):
                    read_records(path)

    def test_external_catalog_links_and_zero_counts(self):
        self.assertEqual(lookup_key({"url": "https://arxiv.org/abs/2501.12345v3"}),
                         ("doi", "10.48550/arxiv.2501.12345"))
        self.assertEqual(lookup_key({"openalex_id": "https://openalex.org/W12"}), ("openalex", "W12"))
        self.assertEqual(lookup_key({"doi": "https://doi.org/10.1234/PAPER"}), ("doi", "10.1234/paper"))
        stats = quality([dict(RECORD, cited_by_count=0), {"id": "second", "title": "Unknown"}],
                        ["cited_by_count"])
        self.assertEqual(stats["coverage"]["cited_by_count"], 1)
        self.assertEqual(stats["missing"], {"second": ["cited_by_count"]})


class GovernanceTests(unittest.TestCase):
    day = "2026-01-10"

    def test_keep_manual_fields_and_evidence(self):
        paper = {**RECORD, "authors": ["Curator"], "method_tags": ["tag"], "verification": {"link_ok": False}}
        row = {**asdict(PAPER), "openalex_id": "W1"}
        changes, issues = propose(paper, [row], self.day)
        self.assertEqual(issues[0]["reason"], "byline_conflict")
        self.assertEqual(set(changes), {"openalex_id"})
        apply_changes(paper, changes, self.day)
        self.assertEqual((paper["authors"], paper["method_tags"], paper["verification"]),
                         (["Curator"], ["tag"], {"link_ok": False}))
        self.assertEqual(propose(paper, [row], self.day)[0], {})
        with self.assertRaises(ValueError):
            apply_changes(paper, changes, self.day)

    def test_ambiguous_and_conflicting_sources(self):
        row = asdict(PAPER)
        for rows in ([row, row], [{**row, "doi": "10.1234/other"}], [{**row, "title": "Unrelated"}]):
            self.assertFalse(propose(RECORD, rows, self.day)[0])
        blank = {**RECORD, "doi": None}
        self.assertFalse(propose(blank, [row], self.day)[0])
        other = {**row, "source": "crossref"}
        self.assertIn("authors", propose(blank, [row, other], self.day)[0])
        protected = {**RECORD, "field_evidence": {"authors": {"status": "unavailable"}}}
        self.assertFalse(propose(protected, [row], self.day)[0])

    def test_pinned_query_and_version_evidence(self):
        class Client:
            def fetch_text(self, url, source):
                self.url = url
                return FEED
        client = Client()
        p = {"id": "first", "title": TITLE, "arxiv_id": "2501.12345v2"}
        result = enrich([p], client=client)
        self.assertIn("id_list=2501.12345v2", client.url)
        self.assertTrue(result["changes"]["first"]["authors"]["evidence"]["url"].endswith("v2"))
        p["arxiv_id"] = "2501.12345v1"
        self.assertNotIn("first", enrich([p], client=client)["changes"])
        p.update(arxiv_id="2501.12345", url="https://arxiv.org/abs/2501.12345v1")
        self.assertNotIn("first", enrich([p], client=client)["changes"])
        self.assertIn("id_list=2501.12345v1", client.url)

    def test_snapshot_collisions_and_quality(self):
        snapshot = {"source": "OpenAlex", "retrieved_on": self.day, "entries": [
            dict(RECORD, openalex_id="W7", retrieved_on="2025-11-29", authorships=[{"name": "Partial"}])]}
        changes = enrich([RECORD], snapshot=snapshot)["changes"]["observations"]
        self.assertEqual(set(changes), {"openalex_id"})
        self.assertEqual(changes["openalex_id"]["evidence"]["checked_at"], "2025-11-29")
        other = {"id": "other", "title": "Second work", "openalex_id": "W7"}
        self.assertFalse(enrich([RECORD, other], snapshot=snapshot)["changes"])
        result = quality([RECORD, dict(other, url="https://doi.org/10.1234/STUDY")])
        self.assertEqual(result["collisions"][0]["field"], "doi")
        self.assertEqual(result["by_year"]["2025"]["total"], 1)


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "scripts/examples/astronomy.json", 2026)

    def test_exact_conflict_fuzzy_and_upgrade(self):
        index = Index([RECORD, {"id": "p", "arxiv_id": "2501.12345", "title": TITLE}])
        self.assertEqual(index.match(asdict(PAPER))["kind"], "duplicate")
        self.assertEqual(index.match(dict(asdict(PAPER), arxiv_id="2501.12345"))["kind"], "conflict")
        self.assertEqual(index.match(dict(asdict(PAPER), title="Other"))["kind"], "conflict")
        self.assertEqual(index.match({"title": TITLE + " II", "year": 2025})["kind"], "possible_version")
        upgraded = index.match(dict(asdict(PAPER), arxiv_id="2501.12345v3", doi="10.1234/print"))
        self.assertEqual(upgraded["kind"], "upgrade")

    def test_deduplicate_and_filter_before_limit(self):
        cfg = replace(self.cfg, output_limit=1)
        fresh = replace(PAPER, title="An exoplanet atmosphere", doi="10.1234/fresh")
        repeated = replace(fresh, source="crossref")
        rows = reconcile([PAPER, fresh, repeated], cfg, [RECORD])
        self.assertEqual(rows["totals"]["duplicate"], 1)
        self.assertEqual(rows["totals"]["repeated_result"], 1)
        item, = rows["candidates"]
        self.assertEqual(set(item["sources"]), {"crossref", "openalex"})
        self.assertNotIn("abstract", item)
        self.assertIn(fresh.title, markdown([item]))
        decisions = [{"candidate_id": item["id"], "decision": "reject", "reason": "outside",
                      "reviewed_at": "2026-01-01"}]
        self.assertFalse(reconcile([fresh], cfg, decisions=decisions)["candidates"])
        self.assertNotEqual(candidate_id(asdict(fresh)), candidate_id(asdict(PAPER)))
        for name, data in [("candidates", [item]), ("decisions", decisions)]:
            jsonschema.validate(data, json.loads((ROOT / f"data/schema/{name}.schema.json").read_text()))

    def test_partial_failure_and_citations(self):
        cfg = replace(self.cfg, citation_seeds=3, seed_filter={"scope.key": "star"})
        seeds = citation_seeds([dict(RECORD, openalex_id="W23", scope={"key": "star"}),
                                dict(RECORD, openalex_id="W24")], cfg)
        self.assertEqual(seeds, ("W23",))
        with patch("scripts.paperkit.discovery.run_source_search", side_effect=[TimeoutError(), [PAPER]]), \
             patch("scripts.paperkit.discovery.search_openalex", return_value=[]) as cited:
            papers, errors = collect(cfg, None, seeds=seeds)
            self.assertEqual(cited.call_args.args[-1], seeds)
            self.assertEqual(papers, [PAPER])
            self.assertEqual(errors[0]["source"], "openalex")

    def test_domain_is_configurable(self):
        other = replace(PAPER, title="Ship traffic flow prediction in waterway networks", abstract="")
        mobile = replace(PAPER, title="Short-term mobile traffic forecasting", abstract="")
        road = replace(PAPER, title="Urban road traffic speed prediction", abstract="")
        source = deepcopy([other, mobile, road])
        cfg = load_config(ROOT / "scripts/configs/traffic-monthly.json", 2026)
        item, = reconcile(source, cfg)["candidates"]
        self.assertEqual(item["title"], road.title)
        self.assertFalse(reconcile(source, self.cfg)["candidates"])
