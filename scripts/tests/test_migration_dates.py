"""Exercise the migration CLI on isolated, synthetic records."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "migrate_readme_to_json.py"
DAY_ONE = "2026-01-01"
DAY_TWO = "2026-01-02"
DAY_THREE = "2026-01-03"
PAPER = "1. [TITS 2015] Synthetic traffic forecasting example [[paper]](https://example.invalid/paper)"
EXTRA = "2. [TITS 2015] Synthetic data-only forecasting example [[paper]](https://example.invalid/extra)"
CODE = "https://example.invalid/code"


class MigrationDatesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.readme = self.root / "README.md"
        self.out = self.root / "papers"
        self.target = self.out / "2015.json"

    def write_readme(self, *entries):
        self.readme.write_text(
            "## 0x00 Papers\n\n### Reviews\n\n" + "\n".join(entries) + "\n",
            encoding="utf-8",
        )

    def migrate(self, day, *flags, expected=0):
        result = subprocess.run(
            [
                sys.executable, str(SCRIPT), "--all",
                "--readme", str(self.readme), "--out-dir", str(self.out),
                "--venues", str(ROOT / "data" / "venues.json"),
                "--today", day, *flags,
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def records(self):
        return json.loads(self.target.read_text(encoding="utf-8"))

    def test_new_record_and_next_day_check_are_byte_identical(self):
        self.write_readme(PAPER)
        self.migrate(DAY_ONE)
        record = self.records()[0]
        self.assertEqual(record["created_at"], DAY_ONE)
        self.assertEqual(record["updated_at"], DAY_ONE)
        self.assertEqual(record["provenance"]["migrated_at"], DAY_ONE)
        original = self.target.read_bytes()
        self.migrate(DAY_TWO, "--check")
        self.migrate(DAY_TWO)
        self.assertEqual(self.target.read_bytes(), original)

    def test_real_change_updates_only_owned_record(self):
        # The second record is later data-owned and no longer in manual README.
        self.write_readme(PAPER, EXTRA)
        self.migrate(DAY_ONE)
        first, extra = self.records()
        self.write_readme(PAPER + f" [[code]]({CODE})")
        original = self.target.read_bytes()
        self.migrate(DAY_TWO, "--check", expected=1)
        self.assertEqual(self.target.read_bytes(), original)
        self.migrate(DAY_TWO)
        changed, carried = self.records()
        self.assertEqual(changed["id"], first["id"])
        self.assertEqual(changed["created_at"], DAY_ONE)
        self.assertEqual(changed["updated_at"], DAY_TWO)
        self.assertEqual(changed["code_url"], CODE)
        self.assertEqual(carried, extra)
        updated = self.target.read_bytes()
        self.migrate(DAY_THREE, "--check")
        self.migrate(DAY_THREE)
        self.assertEqual(self.target.read_bytes(), updated)

    def test_missing_update_timestamp_is_initialized(self):
        self.write_readme(PAPER)
        self.migrate(DAY_ONE)
        record = self.records()[0]
        del record["updated_at"]
        self.target.write_text(json.dumps([record], indent=2) + "\n", encoding="utf-8")
        self.migrate(DAY_TWO)
        repaired = self.records()[0]
        self.assertEqual(repaired["updated_at"], DAY_TWO)
        self.assertEqual(repaired["created_at"], DAY_ONE)
        self.migrate(DAY_THREE, "--check")


if __name__ == "__main__":
    unittest.main()
