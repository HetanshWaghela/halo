import json
import unittest
from pathlib import Path

from competition.initials.scripts.check_friday_grids import check_beam_lean_grid, check_grid
from competition.initials.scripts.modal_serve import expand_grid_entries, load_grid

ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "grids"


class FridayGridCheckTest(unittest.TestCase):
    def test_committed_friday_grids_pass_static_checks(self):
        scale = check_grid(ROOT / "adapter-scale-round10.grid.json", "scale")
        smoke = check_grid(ROOT / "friday-beam-smoke-round10.grid.json", "beam-smoke")
        merged = check_grid(ROOT / "friday-beam-merged-round10.grid.json", "beam-merged")
        lean = check_grid(ROOT / "friday-beam-lean-round12.grid.json", "beam-lean")
        tail = check_grid(ROOT / "friday-tail-screen-round10.grid.json", "tail-screen")
        self.assertEqual(11, scale["entry_count"])
        self.assertEqual(1, smoke["entry_count"])
        self.assertEqual(11, merged["entry_count"])
        self.assertEqual(3_955, merged["search_upper_bound"])
        self.assertEqual(2_655, merged["capability_search_upper_bound"])
        self.assertEqual(7, lean["entry_count"])
        self.assertEqual(900, lean["covered_rows"])
        self.assertEqual(1_100, lean["search_upper_bound"])
        self.assertEqual(700, lean["capability_search_upper_bound"])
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

    def test_lean_beam_grid_orders_gates_first_and_pairs_memory_rows(self):
        lean = check_grid(ROOT / "friday-beam-lean-round12.grid.json", "beam-lean")
        self.assertEqual(
            [
                "exact-validation",
                "correction-controls",
                "memory-name-baseline",
                "private-memory-name-rows",
                "private-memory-name-rows",
                "memory-intrusion-control",
                "memory-intrusion-control",
            ],
            [entry["group"] for entry in lean["entries"]],
        )
        self.assertEqual(
            [
                {"dev": 100, "val-long-u": 100, "val-everyday-u": 100, "val-short-u": 100},
                {"turk": 50, "dev": 50},
                {"name-rows": 100},
                {"name-rows": 100},
                {"name-rows": 100},
                {"turk": 25, "dev": 25},
                {"turk": 25, "dev": 25},
            ],
            [entry["panel_rows"] for entry in lean["entries"]],
        )
        self.assertNotEqual(lean["entries"][0]["tag"], lean["entries"][2]["tag"])

        raw = json.loads((ROOT / "friday-beam-lean-round12.grid.json").read_text(encoding="utf-8"))
        name_entries = raw["runs"][2:5]
        self.assertEqual(["new"] * 3, [entry["wording"] for entry in name_entries])
        self.assertEqual([100] * 3, [entry["row-limit"] for entry in name_entries])
        self.assertEqual(["none", "prompt", "bonus"], [entry.get("memory", "none") for entry in name_entries])
        control_entries = raw["runs"][5:7]
        self.assertEqual([25, 25], [entry["row-limit"] for entry in control_entries])
        self.assertEqual(["prompt", "bonus"], [entry["memory"] for entry in control_entries])
        self.assertEqual(control_entries[0]["memory-store"], control_entries[1]["memory-store"])

    def test_lean_beam_static_check_rejects_gate_entries_out_of_order(self):
        expanded = expand_grid_entries(load_grid(ROOT / "friday-beam-lean-round12.grid.json"))
        reordered = [expanded[1], expanded[0], *expanded[2:]]
        with self.assertRaisesRegex(ValueError, "out of order"):
            check_beam_lean_grid(reordered)

    def test_lean_beam_cost_uses_the_full_smoke_mean_and_80_minute_cap(self):
        cost = json.loads((ROOT / "friday-beam-lean-round12.cost.json").read_text(encoding="utf-8"))
        self.assertEqual(3.610079830199999, cost["smoke"]["mean_row_seconds"])
        self.assertEqual(52.688147566, cost["measured_inputs"]["data_seconds"])
        self.assertEqual(19.380822886999994, cost["measured_inputs"]["load_seconds_per_model"])
        self.assertEqual(5.0, cost["measured_inputs"]["entry_overhead_seconds"])
        self.assertAlmostEqual(4_078.1567836729987, cost["estimate"]["total_seconds"])
        self.assertAlmostEqual(67.96927972788332, cost["estimate"]["total_minutes"])
        self.assertAlmostEqual(4.8598035005436575, cost["estimate"]["total_cost_usd"])
        self.assertEqual(80.0, cost["estimate"]["hard_cap_minutes"])
        self.assertEqual(5.72, cost["estimate"]["hard_cap_cost_usd"])
        self.assertEqual([1, 2, 3, 4, 5, 6, 7], cost["estimate"]["projected_completed_positions_at_cap"])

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

    def test_scale_confirm_grid_covers_reference_and_two_scaled_adapters(self):
        confirm = check_grid(ROOT / "scale-confirm-round13.grid.json", "scale-confirm")
        paths = sorted({entry["volume_path"] for entry in confirm["model_paths"]})
        self.assertEqual(
            [
                "adapters/round10/initials-v3-checkpoint-13252-uniform080",
                "adapters/round10/initials-v3-checkpoint-13252-uniform085",
                "checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252",
            ],
            paths,
        )
        self.assertGreater(confirm["covered_rows"], 0)

    def test_scale_confirm_check_rejects_the_round10_scale_grid(self):
        with self.assertRaises(ValueError):
            check_grid(ROOT / "adapter-scale-round10.grid.json", "scale-confirm")


if __name__ == "__main__":
    unittest.main()
