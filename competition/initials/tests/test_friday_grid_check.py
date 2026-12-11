import json
import unittest
from pathlib import Path

from competition.initials.scripts.check_friday_grids import check_grid

ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "grids"


class FridayGridCheckTest(unittest.TestCase):
    def test_committed_friday_grids_pass_static_checks(self):
        scale = check_grid(ROOT / "adapter-scale-round10.grid.json", "scale")
        smoke = check_grid(ROOT / "friday-beam-smoke-round10.grid.json", "beam-smoke")
        merged = check_grid(ROOT / "friday-beam-merged-round10.grid.json", "beam-merged")
        tail = check_grid(ROOT / "friday-tail-screen-round10.grid.json", "tail-screen")
        self.assertEqual(11, scale["entry_count"])
        self.assertEqual(1, smoke["entry_count"])
        self.assertEqual(11, merged["entry_count"])
        self.assertEqual(3_955, merged["search_upper_bound"])
        self.assertEqual(2_655, merged["capability_search_upper_bound"])
        self.assertEqual(3, tail["entry_count"])
        self.assertEqual(9_072, tail["covered_rows"])

    def test_merged_beam_grid_groups_and_cost_caps_match_the_friday_drop_order(self):
        merged = check_grid(ROOT / "friday-beam-merged-round10.grid.json", "beam-merged")
        self.assertEqual(
            [
                "exact-validation",
                "exact-validation",
                "exact-gate-artifacts",
                "base-prior-sweep",
                "base-prior-sweep",
                "correction-controls",
                "correction-name-rows",
                "private-memory",
                "private-memory",
                "private-memory",
                "private-memory",
            ],
            [entry["group"] for entry in merged["entries"]],
        )
        cost = json.loads((ROOT / "friday-beam-merged-round10.cost.json").read_text(encoding="utf-8"))
        self.assertEqual(5.0, cost["estimate"]["gpu2_hard_cap_usd"])
        self.assertEqual(3.0, cost["estimate"]["capability_hard_cap_usd"])
        self.assertLess(cost["estimate"]["marginal_capability_cost_usd_range"][1], 3.0)
        self.assertEqual("base-prior-sweep", cost["drop_order"][0]["group"])
        self.assertEqual("correction-name-rows", cost["drop_order"][1]["group"])

    def test_teacher_artifact_entry_is_full_row_beam32_on_both_gate_files(self):
        merged = check_grid(ROOT / "friday-beam-merged-round10.grid.json", "beam-merged")
        gate = merged["entries"][2]
        self.assertEqual("exact-gate-artifacts", gate["group"])
        self.assertEqual({"gate600u": 600, "gate300": 300}, gate["panel_rows"])
        self.assertEqual(900, gate["search_upper_bound"])

    def test_tail_screen_grid_has_reference_then_two_published_tail_checkpoints(self):
        tail = check_grid(ROOT / "friday-tail-screen-round10.grid.json", "tail-screen")
        self.assertEqual(
            [3024, 3024, 3024],
            [entry["rows"] for entry in tail["entries"]],
        )
        paths = [entry["volume_path"] for entry in tail["model_paths"]]
        self.assertEqual("checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252", paths[0])
        self.assertEqual("adapters/round10/friday-instruction-tail/checkpoint-512", paths[1])
        self.assertEqual("adapters/round10/friday-instruction-tail/checkpoint-1024", paths[2])


if __name__ == "__main__":
    unittest.main()
