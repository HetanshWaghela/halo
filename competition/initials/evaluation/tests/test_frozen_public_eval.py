import json
import unittest
from pathlib import Path

from evaluation.jsonl import sha256_file

ROOT = Path(__file__).resolve().parents[4]
FROZEN_DIR = ROOT / "competition" / "initials" / "evaluation" / "frozen"
EVAL_SCRIPT = ROOT / "submission" / "eval_public.sh"

EXPECTED = {
    "dev.jsonl": (500, "d2bf50271e177e101aed2ab581abef921ae32c249ab4958b6ad69f6443431745"),
    "tm1.jsonl": (8552, "5a79cf850f17bdd5c202230404ab8717895547427708022faa2e94413736074e"),
    "tm3.jsonl": (503, "302e996df77d89660915268a9dabad81158445414ba5a601dd007e94c82cee2c"),
    "tm1-cai.jsonl": (634, "a64e50ce31b7c7a003516d6f8db5f892b66d01d8496d70fbeecdbb8f0c3fb999"),
    "turk.jsonl": (253, "76c274128b26ed2f5e9d60ad571f2843f9112cae4ca80ba58c012280289ff2d8"),
    "turk-corrected.jsonl": (253, "5ad71d1dea54044d5767813de8c12431946ac6027a0bf015a2a8cc42b5c76e79"),
}


class FrozenPublicEvalTest(unittest.TestCase):
    def test_committed_frozen_panel_hashes_rows_and_manifest(self) -> None:
        manifest = json.loads((FROZEN_DIR / "frozen-panels.manifest.json").read_text(encoding="utf-8"))
        self.assertEqual("v3", manifest["data_version"])
        for filename, (rows, digest) in EXPECTED.items():
            path = FROZEN_DIR / filename
            self.assertTrue(path.is_file(), filename)
            self.assertEqual(digest, sha256_file(path), filename)
            with path.open(encoding="utf-8") as handle:
                self.assertEqual(rows, sum(1 for line in handle if line.strip()), filename)
            self.assertEqual(digest, manifest["files"][filename]["sha256"], filename)
            self.assertEqual(rows, manifest["files"][filename]["rows"], filename)

    def test_public_eval_script_pins_every_frozen_panel_and_supports_instructed_prompts(self) -> None:
        script = EVAL_SCRIPT.read_text(encoding="utf-8")
        for _filename, (_rows, digest) in EXPECTED.items():
            self.assertIn(digest, script)
        self.assertIn("--prompt-variant", script)
        self.assertIn("instructed", script)
        self.assertIn("--max-items", script)
        self.assertIn("--draws 128", script)


if __name__ == "__main__":
    unittest.main()
