#!/usr/bin/env python3
"""`check_evidence_tiers.py` and `evidence_tier.py` (issue #273)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from check_evidence_tiers import problems  # noqa: E402


def study(root, name="study"):
    layer = Path(root) / "validation" / name
    (layer / "reports").mkdir(parents=True)
    (layer / "assets").mkdir()
    return layer


def write_tier(layer, mode):
    """What one run of a two-tier study writes, through the helper only."""
    evidence_tier.report_path(layer / "reports", "evidence", mode).write_bytes(
        json.dumps({"rows": [1, 2], "mode": mode}).encode()
    )
    evidence_tier.asset_path(layer / "assets", "figure", "png", mode).write_bytes(b"png")
    evidence_tier.write_readme(layer, mode, f"# Study\n\nMode `{mode}`.\n", "study-full")


class TierPathTests(unittest.TestCase):
    def test_a_smoke_run_after_a_full_run_leaves_every_full_file_untouched(self):
        # The defect: `just validation` (smoke) rewrote the files a full run had produced.
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            write_tier(layer, "full")
            before = {p: p.read_bytes() for p in layer.rglob("*") if p.is_file()}
            write_tier(layer, "smoke")
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content, path)
            written = {p.name for p in layer.rglob("*") if p.is_file()} - {p.name for p in before}
            self.assertEqual(written, {"evidence_smoke.json", "figure-smoke.png", "README.smoke.md"})
            self.assertEqual(problems(root), [])

    def test_the_smoke_readme_says_what_it_is_and_points_at_the_full_one(self):
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            write_tier(layer, "smoke")
            text = (layer / "README.smoke.md").read_text()
            self.assertTrue(text.startswith("# Study\n\n> **Smoke slice.**"))
            self.assertIn("just study-full", text)
            self.assertIn("<!-- evidence-tier: smoke -->", text)

    def test_spliced_blocks_go_to_the_tier_that_ran(self):
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            hand_written = "# Study\n\nProse.\n\n<!-- evidence:start -->\nold\n<!-- evidence:end -->\n\nMore prose.\n"
            (layer / "README.md").write_bytes(hand_written.encode())
            evidence_tier.splice_readme_blocks(layer, "smoke", {"evidence": "smoke table"}, "Study", "study-full")
            self.assertEqual((layer / "README.md").read_text(), hand_written)
            self.assertIn("smoke table", (layer / "README.smoke.md").read_text())
            evidence_tier.splice_readme_blocks(layer, "full", {"evidence": "full table"}, "Study", "study-full")
            full = (layer / "README.md").read_text()
            self.assertIn("<!-- evidence:start -->\nfull table\n<!-- evidence:end -->", full)
            self.assertIn("More prose.", full)
            self.assertNotIn("old", full)
            self.assertEqual(problems(root), [])

    def test_a_missing_marker_is_an_error_not_an_appended_block(self):
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            (layer / "README.md").write_bytes("# Study\n".encode())
            with self.assertRaises(SystemExit):
                evidence_tier.splice_readme_blocks(layer, "full", {"evidence": "table"}, "Study", "study-full")


class CheckTests(unittest.TestCase):
    def test_a_smoke_report_over_a_full_one_is_found(self):
        # Exactly what issue #273 saw: `summary.json` went from `full` to `smoke` in place.
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            write_tier(layer, "full")
            write_tier(layer, "smoke")
            (layer / "reports" / "evidence.json").write_bytes(
                (layer / "reports" / "evidence_smoke.json").read_bytes()
            )
            found = problems(root)
            self.assertEqual(len(found), 1)
            self.assertIn("validation/study/reports/evidence.json", found[0])

    def test_a_full_report_at_a_smoke_path_is_found(self):
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            (layer / "reports" / "evidence_smoke.json").write_bytes(json.dumps({"mode": "full"}).encode())
            self.assertEqual(len(problems(root)), 1)

    def test_a_tier_key_is_read_too_and_only_at_the_top_level(self):
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            (layer / "reports" / "workflow.json").write_bytes(json.dumps({"tier": "smoke"}).encode())
            (layer / "reports" / "nested.json").write_bytes(json.dumps({"fit": {"mode": "smoke"}}).encode())
            (layer / "reports" / "other.json").write_bytes(json.dumps({"mode": "pre_fit_design"}).encode())
            found = problems(root)
            self.assertEqual(len(found), 1)
            self.assertIn("workflow.json", found[0])

    def test_a_smoke_readme_over_the_full_one_is_found(self):
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            write_tier(layer, "smoke")
            (layer / "README.md").write_bytes((layer / "README.smoke.md").read_bytes())
            found = problems(root)
            self.assertEqual(len(found), 1)
            self.assertIn("validation/study/README.md", found[0])

    def test_an_unstamped_readme_is_not_judged_but_an_unstamped_smoke_readme_is(self):
        with tempfile.TemporaryDirectory() as root:
            layer = study(root)
            (layer / "README.md").write_bytes("# Hand-written\n".encode())
            self.assertEqual(problems(root), [])
            (layer / "README.smoke.md").write_bytes("# Hand-written\n".encode())
            self.assertEqual(len(problems(root)), 1)


if __name__ == "__main__":
    unittest.main()
