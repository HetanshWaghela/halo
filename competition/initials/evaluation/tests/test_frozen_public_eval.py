import json
import os
import subprocess
import sys
import tempfile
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

    def test_embedded_aggregate_reports_all_and_headline_panel_sets(self) -> None:
        script = EVAL_SCRIPT.read_text(encoding="utf-8")
        needle = "  \"$PYTHON_BIN\" - <<'PY'\n"
        start = script.rindex(needle) + len(needle)
        end = script.index("\nPY\n", start)
        aggregate_code = script[start:end]

        def summary(split: str, hits: int, items: int) -> dict:
            section = {"exact_words@3": {"hits": hits, "rate": hits / items}, "items": items}
            return {"split": split, "scores": {"all": section, "by_wording": {"new": section}, "strict": section}}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [
                ("dev", 1, 2),
                ("tm1-cai", 1, 4),
                ("turk-corrected", 1, 1),
                ("tm1", 1, 1),
            ]
            paths = []
            for split, hits, items in rows:
                path = root / f"{split}.json"
                path.write_text(json.dumps(summary(split, hits, items)), encoding="utf-8")
                paths.append(path)
            aggregate_out = root / "aggregate.json"
            env = os.environ.copy()
            env.update(
                {
                    "SUMMARY_FILES": "\n".join(str(path) for path in paths),
                    "AGGREGATE_OUT": str(aggregate_out),
                    "MODEL_ARG": "adapter",
                    "SERVED_MODEL": "adapter",
                    "EVAL_SEED": "42",
                    "EVAL_PROMPT_VARIANT": "plain",
                    "EVAL_PANEL_SUITE": "frozen",
                }
            )
            completed = subprocess.run(
                [sys.executable, "-c", aggregate_code],
                check=False,
                capture_output=True,
                env=env,
                text=True,
            )
            self.assertEqual(0, completed.returncode, completed.stderr)
            aggregate = json.loads(aggregate_out.read_text(encoding="utf-8"))
            self.assertEqual(["dev", "tm1-cai", "turk-corrected"], aggregate["headline_panels"])
            self.assertAlmostEqual(0.6875, aggregate["totals"]["all"]["equal_weight_rate"])
            self.assertAlmostEqual(3 / 7, aggregate["headline_totals"]["all"]["micro_rate"])
            self.assertAlmostEqual((0.5 + 0.25 + 1.0) / 3, aggregate["headline_totals"]["all"]["equal_weight_rate"])


if __name__ == "__main__":
    unittest.main()
