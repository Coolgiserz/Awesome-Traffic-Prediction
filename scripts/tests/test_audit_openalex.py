import unittest

from scripts.audit_openalex import audit, lookup_key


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
