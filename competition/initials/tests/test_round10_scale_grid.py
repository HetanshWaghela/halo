import json
import unittest
from pathlib import Path

from competition.initials.scripts.modal_serve import parse_grid_document

ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "grids"


class Round10ScaleGridTest(unittest.TestCase):
    def test_grid_has_five_scale_points_at_32_draws_and_one_student_pool_entry(self):
        document = json.loads((ROOT / "adapter-scale-round10.grid.json").read_text(encoding="utf-8"))
        entries = parse_grid_document(document)
        self.assertEqual(11, len(entries))
        typing = [entry for entry in entries if entry["panels"] == ["dev"]]
        instruction = [entry for entry in entries if entry["general"] and entry["general_input"] == "instruction"]
        pools = [entry for entry in entries if entry["options"]["draws"] == 128]
        self.assertEqual(5, len(typing))
        self.assertEqual(5, len(instruction))
        self.assertEqual(1, len(pools))
        self.assertTrue(all(entry["options"]["draws"] == 32 for entry in typing))
        self.assertTrue(all(entry["repeats"] == 1 for entry in typing + instruction))
        self.assertEqual([["gate600u", "gate300-aac"]], [entry["panels"] for entry in pools])
        self.assertEqual(
            {
                "checkpoint-13252",
                "initials-v3-checkpoint-13252-uniform075",
                "initials-v3-checkpoint-13252-uniform085",
                "initials-v3-checkpoint-13252-upper-mlp15-34-060",
                "initials-v3-checkpoint-13252-upper-mlp15-34-075",
            },
            {Path(entry["model"]).name for entry in typing},
        )

    def test_cost_estimate_matches_the_grid_shape(self):
        cost = json.loads((ROOT / "adapter-scale-round10.cost.json").read_text(encoding="utf-8"))
        self.assertEqual(11, cost["work"]["grid_entries"])
        self.assertEqual(5, cost["work"]["scales"])
        self.assertEqual(32, cost["work"]["dev_draws_per_scale"])
        self.assertEqual(128, cost["work"]["student_pool_draws"])
        self.assertLess(cost["estimate"]["total_cost_usd"], 2.0)
        self.assertAlmostEqual(1628.28, cost["estimate"]["cold_cache"]["total_wall_seconds"])
        self.assertAlmostEqual(1.940367, cost["estimate"]["cold_cache"]["total_cost_usd"])
        self.assertAlmostEqual(997.1907770386115, cost["estimate"]["warm_cache"]["total_wall_seconds"])
        self.assertAlmostEqual(1.1883190093043454, cost["estimate"]["warm_cache"]["total_cost_usd"])
        self.assertEqual(1, len(cost["adapter_materialization_commands"]))
        self.assertIn("modal_scale_adapters.py", cost["adapter_materialization_commands"][0])
        self.assertEqual(
            "5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0",
            cost["parent_adapter"]["adapter_model_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
