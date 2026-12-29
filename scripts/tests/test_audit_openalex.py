import unittest

from scripts.audit_openalex import audit, lookup_key
from scripts.snapshot_citations import snapshot


class AuditTest(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(lookup_key({"openalex_id": "W1", "doi": "10.1/a"}), ("openalex", "W1"))
        self.assertEqual(lookup_key({"doi": "10.1/A"}), ("doi", "10.1/a"))
        self.assertEqual(lookup_key({"arxiv_id": "2501.12345v2"}), ("doi", "10.48550/arxiv.2501.12345"))

    def test_match_and_coverage(self):
        papers = [{"id": str(i), "title": "A paper", "openalex_id": f"W{i}"} for i in range(4)]
        papers.append({"id": "missing", "title": "No ID"})
        work = {"id": "https://openalex.org/W0", "title": "A Paper!", "cited_by_count": 0,
                "authorships": [{"raw_author_name": "A", "institutions": [
                    {"id": "I1", "display_name": "First"}, {"id": "I2", "display_name": "Second"}]},
                    {"author": {"display_name": "B", "id": "A2"}}]}
        report = audit(papers, {("openalex", "W0"): [work], ("openalex", "W1"): [work, work],
                                ("openalex", "W2"): [{**work, "title": "Another paper"}]})
        self.assertEqual(report["unresolved"], {"1": "ambiguous", "2": "title_mismatch",
                                                "3": "not_found", "missing": "no_identifier"})
        self.assertEqual(report["with_citations"], 1)
        self.assertEqual(report["with_institutions"], 1)
        first, second = report["entries"][0]["authorships"]
        self.assertIsNone(first["id"])
        self.assertEqual([i["name"] for i in first["institutions"]], ["First", "Second"])
        self.assertEqual(second["institutions"], [])


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.papers = [{"id": "one", "title": "One", "openalex_id": "W1"},
                       {"id": "two", "title": "Two", "openalex_id": "W2"}]
        work = {"id": "https://openalex.org/W1", "title": "ONE", "cited_by_count": 0,
                "authorships": [
                    {"author": {"display_name": "First"}, "institutions": [
                        {"id": "https://openalex.org/I1", "display_name": "Lab", "type": "facility"},
                        {"id": "https://openalex.org/I2", "display_name": "College", "type": "education"}]},
                    {"author": {"display_name": "Second", "id": "A3"}, "institutions": [
                        {"id": "https://openalex.org/I1", "display_name": "Lab", "type": "facility"}]}]}
        self.report = audit(self.papers, {("openalex", "W1"): [work]})
        self.previous = {"retrieved_on": "2025-01-01", "entries": [
            {"id": "two", "title": "Two", "openalex_id": "W2", "cited_by_count": 18,
             "authorships": [{"name": "Past", "institutions": ["I3"]}]}],
            "institutions": {"I3": {"name": "Archive", "type": "archive"}}}

    def test_author_links_zero_and_original_date(self):
        result = snapshot(self.papers, self.report, self.previous)
        one, two = result["entries"]
        self.assertEqual(one["cited_by_count"], 0)
        self.assertEqual(result["institutions"]["I1"]["type"], "facility")
        self.assertEqual(one["authorships"][0]["institutions"], ["I1", "I2"])
        self.assertEqual(one["authorships"][1]["institutions"], ["I1"])
        self.assertEqual(two["retrieved_on"], "2025-01-01")
        self.assertIn("I3", result["institutions"])
        self.assertEqual(snapshot(self.papers, self.report, result), result)

    def test_reject_bad_reports_and_skip_changed_identity(self):
        with self.assertRaises(ValueError):
            snapshot(self.papers, {**self.report, "entries": []}, self.previous)
        with self.assertRaisesRegex(ValueError, "predates"):
            snapshot(self.papers, {**self.report, "retrieved_at": "2024-01-01"}, self.previous)
        with self.assertRaisesRegex(ValueError, "current catalog"):
            snapshot(self.papers, {**self.report, "unresolved": {}}, self.previous)
        self.papers[1]["openalex_id"] = "W99"
        self.assertEqual(snapshot(self.papers, self.report, self.previous)["count"], 1)
        self.papers[0]["openalex_id"] = "W99"
        with self.assertRaises(ValueError):
            snapshot(self.papers, self.report, self.previous)

    def test_incomplete_response_keeps_prior_observation(self):
        good = {"title": "One", "id": "W1", "cited_by_count": 0, "authorships": []}
        for partial in [{"cited_by_count": 10}, {"authorships": [], "cited_by_count": None}]:
            matches = {("openalex", "W1"): [good], ("openalex", "W2"): [{"title": "Two", "id": "W2", **partial}]}
            report = audit(self.papers, matches)
            self.assertEqual(report["unresolved"], {"two": "incomplete_record"})
            two = snapshot(self.papers, report, self.previous)["entries"][1]
            self.assertEqual(two["cited_by_count"], 18)
            self.assertEqual(two["retrieved_on"], self.previous["retrieved_on"])
            self.assertEqual(two["authorships"], self.previous["entries"][0]["authorships"])
