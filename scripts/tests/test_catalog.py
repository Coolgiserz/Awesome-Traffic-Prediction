"""Offline regression cases for the catalog and its generated views."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_catalog import check_coverage, check_paper
from scripts.enrich_openalex import apply_crossref, apply_work
from scripts.migrate_readme_to_json import build_record, iter_readme_entries
from scripts.yearly_hotspots import build_year_counters, load_catalog, parse_candidates

PAPER = {
    "id": "example-2018", "year": 2018, "title": "Traffic Flow Prediction",
    "venue_id": "iclr", "paper_url": "https://example.org/article",
}
ENTRY = "1. [ICLR 2018] Traffic Flow Prediction [[paper]](https://example.org/article)"
BLOCK = f"<!-- START AUTO RECENT PAPERS -->\n#### 2018\n{ENTRY}\n<!-- END AUTO RECENT PAPERS -->"


class CatalogTest(unittest.TestCase):
    def test_annual_list_coverage(self):
        papers = {PAPER["id"]: PAPER}
        check_coverage(BLOCK, papers)
        for broken in (
            BLOCK.replace(ENTRY, ""),
            BLOCK.replace(ENTRY, ENTRY + "\n" + ENTRY),
            BLOCK.replace("Flow", "Speed"),
            BLOCK.replace("/article", "/unrelated"),
            BLOCK.replace("#### 2018", "#### 2019"),
            BLOCK + BLOCK,
        ):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                check_coverage(broken, papers)

    def test_invalid_code_fields(self):
        for url in [PAPER["paper_url"], "https://arxiv.org/abs/1610.00081", "https://example.org/foo.PDF?x=1"]:
            for field in [{"code_url": url}, {"code_links": [{"label": "code", "url": url}]}]:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    check_paper({**PAPER, **field}, {"iclr": {}}, {})

    def test_reject_missing_references_or_contradictory_status(self):
        for field in [
            {"datasets": ["unknown"]},
            {"venue_id": "missing"},
            {"verification": {"link_ok": True}},
            {"status": "dead_link", "verification": {"link_ok": True, "link_checked_at": "2026-01-02"}},
            {"impact": {"tier": "landmark"}},
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_paper({**PAPER, **field}, {"iclr": {}}, {})

    def test_metadata_is_independent_of_availability(self):
        for apply, work in [(apply_work, {"doi": "https://doi.org/10.1234/test"}),
                            (apply_crossref, {"DOI": "10.1234/test"})]:
            with self.subTest(provider=apply.__name__):
                record = {**PAPER, "verification": {"link_ok": False, "link_checked_at": "2026-01-02"}}
                apply(record, work, "2026-03-03")
                self.assertEqual(record["paper_url"], PAPER["paper_url"])
                self.assertIs(record["verification"]["link_ok"], False)
                self.assertEqual(record["verification"]["link_checked_at"], "2026-01-02")
                self.assertEqual(record["verification"]["checked_at"], "2026-03-03")
                record["paper_url"] = None
                apply(record, work, "2026-04-04")
                self.assertEqual(record["paper_url"], "https://doi.org/10.1234/test")
                self.assertIsNone(record["verification"]["link_ok"])
                self.assertNotIn("link_checked_at", record["verification"])

    def test_import_ignores_generated_sections(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp, "README.md")
            src.write_text("## 0x00 Papers\n### Reviews\n" + BLOCK + "\n" + ENTRY + "\n", encoding="utf-8")
            self.assertEqual(len(iter_readme_entries(src)), 1)
            self.assertEqual(parse_candidates(src), [(2018, PAPER["title"])])

    def test_migration_does_not_restore_unrelated_code(self):
        title = "DNN-Based Prediction Model for Spatio-Temporal Data"
        wrong = "https://arxiv.org/abs/1610.00081"
        entry = {"title": title, "venue": "SIGSPATIAL", "year": 2016, "section": "deep_learning",
                 "links": {"paper": PAPER["paper_url"], "code": wrong}, "readme_line": 1}
        record = build_record(entry, 1, {"code_url": wrong}, None)
        self.assertIsNone(record["code_url"])
        self.assertEqual(record["code_links"], [])

    def test_hotspots_count_ids_once_and_keep_distinct_identical_titles(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp, "2018.json")
            file.write_text(json.dumps([PAPER, PAPER]), encoding="utf-8")
            counters = build_year_counters(load_catalog(Path(tmp)), set())
            self.assertEqual(counters[2018]["traffic flow"], 1)
            file.write_text(json.dumps([PAPER, {**PAPER, "id": "other-2018"}]), encoding="utf-8")
            self.assertEqual(len(load_catalog(Path(tmp))), 2)
            file.write_text(json.dumps([PAPER, {**PAPER, "title": "Another title"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_catalog(Path(tmp))


if __name__ == "__main__":
    unittest.main()
