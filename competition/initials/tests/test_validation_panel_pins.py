import json
import unittest
from pathlib import Path

from competition.initials.evaluation.jsonl import read_jsonl, sha256_file

ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "validation"


class ValidationPanelPinsTest(unittest.TestCase):
    def test_manifest_hashes_rows_and_bytes_match_the_committed_files(self):
        manifest = json.loads((ROOT / "validation-panels.manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            {
                "gate300-aac.jsonl",
                "gate300.jsonl",
                "gate300u.jsonl",
                "gate600u.jsonl",
                "val-everyday-u.jsonl",
                "val-long-u.jsonl",
                "val-short-u.jsonl",
            },
            set(manifest["files"]),
        )
        for name, info in manifest["files"].items():
            path = ROOT / name
            self.assertEqual(info["sha256"], sha256_file(path), name)
            self.assertEqual(info["bytes"], path.stat().st_size, name)
            self.assertEqual(info["rows"], len(read_jsonl(path)), name)

    def test_gate600u_nests_gate300u_byte_for_byte(self):
        gate300 = (ROOT / "gate300u.jsonl").read_bytes().splitlines(keepends=True)
        gate600 = (ROOT / "gate600u.jsonl").read_bytes().splitlines(keepends=True)
        self.assertEqual(300, len(gate300))
        self.assertEqual(600, len(gate600))
        self.assertEqual(gate300, gate600[:300])

    def test_seen_gate300_has_exactly_75_aac_rows(self):
        rows = read_jsonl(ROOT / "gate300.jsonl")
        aac = [row for row in rows if str((row.get("meta") or {}).get("validation_domain")) == "aac"]
        self.assertEqual(75, len(aac))
        filtered = read_jsonl(ROOT / "gate300-aac.jsonl")
        self.assertEqual(aac, filtered)


if __name__ == "__main__":
    unittest.main()
