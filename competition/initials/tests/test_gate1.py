import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.gate1 import evaluate_gate, format_report


def summary(tm1_rate, tm1_hits, drop):
    return {
        "panels": {
            "tm1": {
                "metrics": {"new": {"exact_words@3": {"hits": tm1_hits, "rate": tm1_rate}}},
                "by_wording_items": {"new": 500},
            }
        },
        "general": {
            "categories": {
                "arithmetic": {"items": 100, "drop_points": drop},
                "knowledge": {"items": 100, "drop_points": 0.0},
            }
        },
    }


class Gate1Test(unittest.TestCase):
    def test_passes_at_thresholds(self):
        result = evaluate_gate(summary(0.11, 55, 0.0), summary(0.19, 95, 2.0), Path("base.json"), Path("tuned.json"))
        self.assertTrue(result["passes"])
        self.assertAlmostEqual(8.0, result["gain_points"])
        self.assertIn("gate1 PASS", format_report(result))

    def test_fails_below_tm1_minimum(self):
        result = evaluate_gate(summary(0.05, 25, 0.0), summary(0.18, 90, 0.0), Path("base.json"), Path("tuned.json"))
        self.assertFalse(result["checks"]["tm1_minimum"])
        self.assertFalse(result["passes"])

    def test_fails_below_gain_minimum(self):
        result = evaluate_gate(summary(0.12, 60, 0.0), summary(0.19, 95, 0.0), Path("base.json"), Path("tuned.json"))
        self.assertFalse(result["checks"]["gain_minimum"])
        self.assertFalse(result["passes"])

    def test_fails_on_general_drop(self):
        result = evaluate_gate(summary(0.05, 25, 0.0), summary(0.25, 125, 2.1), Path("base.json"), Path("tuned.json"))
        self.assertFalse(result["checks"]["general_drop"])
        self.assertIn("arithmetic", format_report(result))

    def test_cli_reads_json_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.json"
            tuned = root / "tuned.json"
            base.write_text(json.dumps(summary(0.08, 40, 0.0)))
            tuned.write_text(json.dumps(summary(0.22, 110, 1.0)))
            script = Path(__file__).resolve().parents[1] / "scripts" / "gate1.py"
            result = subprocess.run(
                [sys.executable, str(script), "--base", str(base), "--tuned", str(tuned)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("gain=14.00 points", result.stdout)
            self.assertIn("gate1 PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
