import unittest
from pathlib import Path

from ruamel.yaml import YAML


class SubmissionManifestTest(unittest.TestCase):
    def test_critical_yaml_types_remain_valid(self):
        root = Path(__file__).resolve().parents[3]
        manifest = YAML(typ="safe").load((root / "competition/submission.yaml").read_text(encoding="utf-8"))
        self.assertIsInstance(manifest["schema"], int)
        self.assertIsInstance(manifest["run"]["gpus"], int)
        self.assertIn("minutes", manifest["run"])
        self.assertIsInstance(manifest["run"]["minutes"], int)
        self.assertEqual(238, manifest["run"]["minutes"])
        self.assertIsInstance(manifest["result"]["repeats"], int)
        self.assertIsInstance(manifest["result"]["seed"], int)
        self.assertIsInstance(manifest["result"]["baseline"], int | float)
        self.assertIsInstance(manifest["result"]["value"], int | float)
        self.assertIsInstance(manifest["result"]["points"], list)
        for row in manifest["result"]["points"]:
            self.assertEqual({"label", "baseline", "value"}, set(row))
            self.assertIsInstance(row["label"], str)
            self.assertIsInstance(row["baseline"], int | float)
            self.assertIsInstance(row["value"], int | float)
        self.assertIsInstance(manifest["final_review"], bool)
        self.assertTrue(all(isinstance(value, str) for value in manifest["extra"].values()))


if __name__ == "__main__":
    unittest.main()
