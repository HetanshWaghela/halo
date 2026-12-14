import copy
import unittest
from pathlib import Path

from ruamel.yaml import YAML

from competition.initials.scripts.manifest_points import build_points, load_receipt, measured_table, points_yaml

RECEIPT_PATH = "submission/frozen-evidence.json"


def receipt():
    return load_receipt(Path(__file__).resolve().parents[3] / RECEIPT_PATH)


class ManifestPointsTest(unittest.TestCase):
    def test_builds_plain_and_four_shot_points_for_every_reported_aggregate(self):
        points = build_points(receipt())
        self.assertEqual(22, len(points))
        self.assertTrue(all(list(row) == ["label", "baseline", "value"] for row in points))
        self.assertEqual(2, sum(row["label"].startswith("equal-weight mean over six frozen panels") for row in points))
        self.assertEqual(12, sum(row["label"].startswith("frozen panel") for row in points))
        self.assertEqual(2, sum("micro mean" in row["label"] for row in points))
        self.assertEqual(6, sum(row["label"].startswith("seed ") for row in points))
        self.assertEqual(11, sum("plain base reference" in row["label"] for row in points))
        self.assertEqual(11, sum("four-shot base reference" in row["label"] for row in points))
        self.assertEqual(
            2,
            sum(row["label"].startswith("frozen panel tm1 mean over the first 1,000 rows;") for row in points),
        )

    def test_known_measured_values(self):
        points = build_points(receipt())
        by_label = {row["label"]: row for row in points}
        row = by_label["frozen panel tm1-cai mean; plain base reference; seeds 42,17,73"]
        self.assertAlmostEqual(0.15772870662460567, row["baseline"])
        self.assertAlmostEqual(64.19558359621452, row["value"])
        row = by_label["micro mean over 3143 rows per seed; four-shot base reference; seeds 42,17,73"]
        self.assertAlmostEqual(7.158765510658607, row["baseline"])
        self.assertAlmostEqual(56.09290486796055, row["value"])
        row = by_label["seed 42 equal-weight mean over six frozen panels; four-shot base reference"]
        self.assertAlmostEqual(7.692616064150088, row["baseline"])
        self.assertAlmostEqual(58.94404269428792, row["value"])

    def test_manifest_points_match_the_generated_receipt_points(self):
        root = Path(__file__).resolve().parents[3]
        manifest = YAML(typ="safe").load((root / "competition/submission.yaml").read_text(encoding="utf-8"))
        points = build_points(receipt())
        self.assertEqual(points, manifest["result"]["points"][: len(points)])
        extra = manifest["result"]["points"][len(points) :]
        self.assertEqual(17, len(extra))
        self.assertTrue(
            all(
                row["label"].startswith(
                    (
                        "sealed fresh set",
                        "diagnostic, not exact@3: sealed fresh set",
                        "adapter rebuilt by the from-scratch rerun",
                    )
                )
                for row in extra
            )
        )
        self.assertEqual(points[0]["baseline"], manifest["result"]["baseline"])
        self.assertEqual(points[0]["value"], manifest["result"]["value"])

    def test_yaml_output_has_template_point_shape(self):
        document = YAML(typ="safe").load(points_yaml(build_points(receipt())))
        self.assertIn("points", document)
        self.assertEqual(22, len(document["points"]))
        for row in document["points"]:
            self.assertEqual({"label", "baseline", "value"}, set(row))
            self.assertIsInstance(row["label"], str)
            self.assertIsInstance(row["baseline"], int | float)
            self.assertIsInstance(row["value"], int | float)

    def test_rejects_a_missing_cell(self):
        broken = copy.deepcopy(receipt())
        broken["cells"].pop("shipped/seed42/tm1-cai")
        with self.assertRaisesRegex(ValueError, "expected 54"):
            measured_table(broken)

    def test_rejects_an_unvalidated_cell(self):
        broken = copy.deepcopy(receipt())
        broken["cells"]["shipped/seed42/tm1-cai"]["validation"]["status"] = "missing"
        with self.assertRaisesRegex(ValueError, "matched validation"):
            measured_table(broken)


if __name__ == "__main__":
    unittest.main()
