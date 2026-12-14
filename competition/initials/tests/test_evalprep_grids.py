import json
import unittest
from pathlib import Path

from competition.initials.scripts.check_friday_grids import validation_panel_info
from competition.initials.scripts.modal_serve import expand_grid_entries, load_grid

GRID_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "grids"
TAIL_MODEL = "/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024"
CANDIDATE_INPUT = {
    "run_name": "r10-winning-arm-v1",
    "adapter_path": "/mnt/halo/stage3-ce/r10-winning-arm-v1/checkpoint-1024",
    "supplied_adapter_path": "/mnt/halo/stage3-ce/r10-winning-arm-v1/checkpoint-1024",
    "resolved_adapter_path": "/mnt/halo/stage3-ce/r10-winning-arm-v1/checkpoint-1024",
    "adapter_sha256": "a" * 64,
    "adapter_config_sha256": "c" * 64,
    "candidate_standin": False,
    "run_name_binding": {
        "mechanism": "checkpoint_parent_run_directory",
        "checkpoint_parent_run_name": "r10-winning-arm-v1",
        "standin_override_supplied": False,
    },
}
U_PANELS = ["val-long-u", "val-everyday-u", "val-short-u"]


class EvalPrepGridsTest(unittest.TestCase):
    def check_tail_grid(self, name: str, seeds: list[int]) -> None:
        entries = expand_grid_entries(load_grid(GRID_DIR / name))
        self.assertEqual(len(seeds), len(entries))
        for entry, seed in zip(entries, seeds, strict=True):
            self.assertEqual(TAIL_MODEL, entry["model"])
            self.assertEqual(U_PANELS, entry["panels"])
            self.assertEqual(seed, entry["seed"])
            self.assertFalse(entry["general"])
            self.assertEqual("v3", entry["data_version"])
            self.assertEqual("filter", entry["options"]["decode"])
            self.assertEqual("seqlogprob", entry["options"]["rank"])
            self.assertEqual(128, entry["options"]["draws"])
            self.assertEqual(1.0, entry["options"]["temperature"])
            self.assertEqual(1.0, entry["options"]["top_p"])
            self.assertIsNone(entry["options"]["row_limit"])

    def test_tail_u_seed42_grid_shape(self):
        self.check_tail_grid("evalprep-tail-u-filter128-seed42.grid.json", [42])

    def test_tail_u_seed42_seed17_grid_shape(self):
        self.check_tail_grid("evalprep-tail-u-filter128-seeds42-17.grid.json", [42, 17])

    def test_u_panel_manifest_hashes_and_full_rows(self):
        info = validation_panel_info()
        self.assertEqual(524, info["val-long-u"]["rows"])
        self.assertEqual(1000, info["val-everyday-u"]["rows"])
        self.assertEqual(1500, info["val-short-u"]["rows"])
        self.assertEqual(
            "99804b5c3be5b71701f6735b454c248c0fa5ffa634188aa34ecde2684642f02a",
            info["val-long-u"]["sha256"],
        )
        self.assertEqual(
            "e8522d5db88b951788ffeeaef3e04b31b2131378a381cc1d2d2253691a44349e",
            info["val-everyday-u"]["sha256"],
        )
        self.assertEqual(
            "71123cade3383892bbc5931d2cc0fad4cb343cd4f39aa5d962de58a806b8e6eb",
            info["val-short-u"]["sha256"],
        )

    def test_tail_cost_file_has_guarded_unique_capped_launch_lines(self):
        document = json.loads((GRID_DIR / "evalprep-tail-u-filter128.cost.json").read_text(encoding="utf-8"))
        self.assertEqual("prepared_not_launched", document["status"])
        seed42 = document["alternatives"]["seed42_only"]
        both = document["alternatives"]["seeds42_and_17_same_warm_container"]
        self.assertEqual(30, seed42["hard_cap_minutes"])
        self.assertEqual(50, both["hard_cap_minutes"])
        self.assertIn("r10-evalprep-tail-u-filter128-s42-$(date -u", seed42["launch_line"])
        self.assertIn("--mode grid", seed42["launch_line"])
        self.assertIn("--hard-cap-minutes 30", seed42["launch_line"])
        self.assertIn("evalprep-tail-u-filter128-seed42.grid.json", seed42["launch_line"])
        self.assertIn("--hard-cap-minutes 50", both["launch_line"])
        self.assertIn("evalprep-tail-u-filter128-seeds42-17.grid.json", both["launch_line"])
        self.assertEqual(38, seed42["modal_timeout_minutes"])
        self.assertEqual(58, both["modal_timeout_minutes"])
        self.assertEqual(2.717, seed42["cap_cost_usd"])
        self.assertEqual(2.717, seed42["worst_case_cost_usd"])
        self.assertEqual(4.147, both["cap_cost_usd"])
        self.assertEqual(4.147, both["worst_case_cost_usd"])
        self.assertEqual(8, document["modal_timeout_margin_minutes"])
        self.assertLess(seed42["expected_cost_usd_range"][1], seed42["cap_cost_usd"])
        self.assertLess(both["expected_cost_usd_range"][1], both["cap_cost_usd"])

    def test_fresh_prospective_grid_shape_and_cost_guards(self):
        entries = expand_grid_entries(load_grid(GRID_DIR / "fresh-prospective-replication-authorship.grid.json"))
        self.assertEqual(9, len(entries))
        self.assertEqual(["fresh-main", "fresh-authorship"], entries[0]["panels"])
        self.assertEqual([42, 17, 73], [entry["seed"] for entry in entries[:3]])
        by_decode = {}
        for entry in entries:
            by_decode.setdefault(entry["options"]["decode"], []).append(entry)
        self.assertEqual({"filter", "regex"}, set(by_decode))
        self.assertEqual(6, len(by_decode["filter"]))
        self.assertEqual(3, len(by_decode["regex"]))
        self.assertTrue(all(entry["options"]["rank"] == "seqlogprob" for entry in by_decode["filter"]))
        self.assertTrue(all(entry["options"]["rank"] == "freq" for entry in by_decode["regex"]))
        self.assertTrue(all(entry["options"]["draws"] == 128 for entry in entries))
        self.assertFalse(any(entry["model"] == "candidate" or "candidate_identity" in entry for entry in entries))
        grid_text = (GRID_DIR / "fresh-prospective-replication-authorship.grid.json").read_text(encoding="utf-8")
        self.assertNotIn('"model": "candidate"', grid_text)
        cost_text = (GRID_DIR / "fresh-prospective-replication-authorship.cost.json").read_text(encoding="utf-8")
        document = json.loads(cost_text)
        self.assertEqual("prepared_not_launched", document["status"])
        self.assertIsNone(document["nominee"])
        self.assertEqual("not_applicable", document["promotion_endpoint"])
        self.assertEqual(4140, document["rows"]["sampled_prompts_total"])
        self.assertEqual("(172 + 288) x 3 systems x 3 seeds", document["rows"]["sampled_prompts_basis"])
        self.assertEqual(529920, document["rows"]["draws_total"])
        self.assertEqual(576, document["rows"]["teacher_forced_scores_total"])
        self.assertEqual(["tail", "four-shot-base"], document["teacher_scored_systems"])
        self.assertEqual(["parent", "replay", "tail"], document["exposure_union"]["stages"])
        self.assertEqual("stage3", document["exposure_union"]["excluded"][0]["stage"])
        self.assertEqual(75, document["hard_cap_minutes"])
        self.assertEqual(83, document["modal_timeout_minutes"])
        self.assertEqual([32.1, 39.4], document["expected_minutes_range"])
        self.assertEqual([2.3, 2.82], document["expected_cost_usd_range"])
        self.assertEqual(5.93, document["worst_case_cost_usd"])
        self.assertIn("--mode grid", document["launch_line"])
        self.assertIn("<local-path>", document["launch_line"])
        self.assertNotIn("/Users/Hetansh/", cost_text)
        self.assertEqual("<local-path>", document["launch_checkout"])
        self.assertIn("--hard-cap-minutes 75", document["launch_line"])
        self.assertIn("--no-nominee", document["launch_line"])
        self.assertIn("--fresh-seal-sha256 4bb677eb542013e0f0022f96a81d50eec08f293efd3960b17c10174e840c16d5", document["launch_line"])
        self.assertNotIn("--candidate-", document["launch_line"])
        smoke = document["smoke_only_rehearsal"]
        self.assertIn("--mode smoke-only", smoke["launch_line"])
        self.assertIn("<local-path>", smoke["launch_line"])
        self.assertIn("--no-nominee", smoke["launch_line"])
        self.assertNotIn("--candidate-", smoke["launch_line"])
        self.assertEqual(15, smoke["hard_cap_minutes"])
        self.assertEqual(23, smoke["modal_timeout_minutes"])
        self.assertEqual(1.645, smoke["worst_case_cost_usd"])
        self.assertIn("git merge --ff-only r10-fresh-tailonly", document["preseal_code_steps"])
        self.assertIn("git merge --no-edit a2e91293e6318aec2aa3b8408cc349a72029da08", document["staging_steps"])
        self.assertIn("target hashes", " ".join(document["staging_steps"]))
        self.assertIn("--fresh-seal-sha256 4bb677eb542013e0f0022f96a81d50eec08f293efd3960b17c10174e840c16d5", document["analysis_line"])
        self.assertIn("parent=<local-path>", document["analysis_line"])
        self.assertNotIn("stage3=", document["analysis_line"])
        self.assertEqual(TAIL_MODEL, document["adapter_pin"]["path"])
        self.assertIn("not part of the one-shot fresh job", document["excluded_diagnostics"]["memory_privacy"])

    def test_base_cost_file_has_exact_public_commands_and_capped_launch_line(self):
        document = json.loads((GRID_DIR / "evalprep-base-frozen-public.cost.json").read_text(encoding="utf-8"))
        self.assertEqual("prepared_not_launched", document["status"])
        self.assertEqual(130, document["hard_cap_minutes"])
        self.assertIn("--mode frozen-public", document["launch_line"])
        self.assertIn("--hard-cap-minutes 130", document["launch_line"])
        self.assertIn("r10-evalprep-base-frozen-public-$(date -u", document["launch_line"])
        commands = [row["command"] for row in document["invocations"]]
        self.assertEqual(6, len(commands))
        self.assertEqual(
            "bash submission/eval_public.sh nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 42",
            commands[0],
        )
        self.assertEqual(
            "bash submission/eval_public.sh nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 73 instructed",
            commands[-1],
        )
        self.assertTrue(document["settings"]["one_warm_vllm_server"])
        self.assertEqual(138, document["modal_timeout_minutes"])
        self.assertEqual(8, document["modal_timeout_margin_minutes"])
        self.assertEqual(9.867, document["cap_cost_usd"])
        self.assertEqual(9.867, document["worst_case_cost_usd"])
        self.assertLess(document["cautious_upper_cost_usd"], document["cap_cost_usd"])


if __name__ == "__main__":
    unittest.main()
