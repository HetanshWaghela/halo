import json
import tempfile
import threading
import unittest
from pathlib import Path

from evaluation.jsonl import read_jsonl
from evaluation.mock_server import Handler, serve
from evaluation.panels import relabel_rows, training_texts_from_files, turk_corrected_rows, turk_dialogue_rows
from evaluation.repair import manual_completion, simulate_strategy1
from evaluation.run import run
from evaluation.tests.test_protocol import args_for, row_for
from scripts.keystroke_sim import summarize_strategy_run

FIXTURE = Path(__file__).parent / "fixtures" / "scoring-off-per-item.jsonl"


class EvalFixTest(unittest.TestCase):
    def start_server(self):
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.stop_server, server, thread)
        return server.server_address[1]

    @staticmethod
    def stop_server(server, thread) -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        with Handler.state.lock:
            Handler.state.requests.clear()
            Handler.state.completion_requests.clear()

    def run_one(self, root: Path, port: int, **overrides):
        items = root / "items.jsonl"
        items.write_text(
            json.dumps(row_for("I have to go to the bathroom.", "i h t g t t b")) + "\n", encoding="utf-8"
        )
        summary = run(args_for(root, items, port, **overrides))
        item = read_jsonl(root / "out" / "per-item.jsonl")[0]
        return summary, item

    def test_freq_scoring_is_opt_in_and_byte_stable(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            _, item = self.run_one(Path(directory), port)
            self.assertEqual(0.0, item["candidates"][0]["logprob"])
            self.assertFalse(item["rank"]["score_candidates"])
            with Handler.state.lock:
                self.assertEqual([], Handler.state.completion_requests)
            self.assertEqual(FIXTURE.read_bytes(), (Path(directory) / "out" / "per-item.jsonl").read_bytes())

    def test_score_flags_enable_candidate_scoring(self) -> None:
        port = self.start_server()
        for overrides, expected_models in (
            ({"score_candidates": True}, ["mock"]),
            ({"score_base": True, "base_model": "base"}, ["mock", "base"]),
            ({"rank": "logprob"}, ["mock"]),
        ):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as directory:
                _, item = self.run_one(Path(directory), port, **overrides)
                self.assertTrue(item["rank"]["score_candidates"])
                self.assertNotEqual(0.0, item["candidates"][0]["logprob"])
                with Handler.state.lock:
                    models = [payload["model"] for payload in Handler.state.completion_requests]
                    Handler.state.completion_requests.clear()
                self.assertEqual(expected_models, models)

    def test_max_tokens_are_recorded_per_item_and_summarized(self) -> None:
        port = self.start_server()
        letters = " ".join(["a"] * 41)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            items.write_text(json.dumps(row_for("A " * 40 + "A.", letters)) + "\n", encoding="utf-8")
            summary = run(args_for(root, items, port))
            item = read_jsonl(root / "out" / "per-item.jsonl")[0]
            self.assertEqual(57, item["max_tokens"])
            self.assertEqual({"min": 57, "median": 57, "max": 57}, summary["sampler"]["max_tokens"])
            self.assertIn("letter symbols", summary["sampler"]["max_tokens_rule"])
            self.assertNotEqual(40, summary["sampler"]["max_tokens"])

    def test_turk_panels_label_rows_against_training_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / "train.jsonl"
            train.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "Conversation so far: (none)\n\nLetters: n"},
                            {"role": "assistant", "content": "No, I'm fine standing up."},
                        ],
                        "meta": {"letters": "n"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            training_texts = training_texts_from_files([train])
            tsv = (
                "set\tid\tturn1\tturn2\tturn3\tturn4\tturn5\tturn6\n"
                "test\td1\tSit?\tNo, I'm fine standing up.\tx\tx\tx\tx\n"
            )
            original = turk_dialogue_rows(tsv, "test-license", training_texts)[0]
            corrected = turk_corrected_rows(
                json.dumps([{"dialog": "d1", "turns": [{"turn": "Sit?"}, {"turn": "No, I'm fine standing up."}]}]),
                training_texts=training_texts,
            )[0]
            for row in (original, corrected):
                self.assertEqual("repeated", row["meta"]["wording"])
                self.assertTrue(row["meta"]["near_duplicate"])

    def test_relabel_rows_changes_selection_labels_and_manifest_is_written(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            target = "I have to go to the bathroom."
            train.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "ordinary prompt"},
                            {"role": "assistant", "content": target},
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rows = relabel_rows([{"target": target, "wording": "new"}], training_texts_from_files([train]))
            self.assertEqual("repeated", rows[0]["wording"])
            self.assertTrue(rows[0]["near_duplicate"])
            summary, item = self.run_one(root, port, training_file=[train], training_recipe="unknown-recipe")
            self.assertEqual("repeated", item["wording"])
            self.assertTrue(item["near_duplicate"])
            manifest = json.loads((root / "out" / "panel-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual("known", manifest["recipe"]["status"])
            self.assertEqual(1, len(manifest["training_files"]))
            self.assertEqual(64, len(manifest["training_files"][0]["sha256"]))
            self.assertEqual(manifest["training_files"], summary["training_labels"]["files"])

    def test_manual_fallback_and_dead_end_features(self) -> None:
        result = simulate_strategy1("Go home.", "g h", ["Go store."], lambda letters: [], lambda a, b: a == b, 3, 1)
        self.assertFalse(result["success"])
        self.assertEqual(1, result["selection_presses"])
        self.assertGreaterEqual(result["fallback_completion_presses"], 1)
        self.assertEqual(result["repair_key_presses"] + result["fallback_completion_presses"], result["key_presses"])
        contraction = manual_completion("I'm ready.", "I am ready.")
        self.assertGreater(contraction["presses"], 0)
        dead = simulate_strategy1(
            "I'm ready.", "i m r", ["I am ready."], lambda letters: [], lambda a, b: a == b, 3, 1
        )
        self.assertEqual("no-repairable-difference", dead["stop_reason"])
        self.assertIn("contractions", dead["dead_end_features"])
        self.assertIn("fallback_rule", dead)

    def test_repair_sim_cache_shares_prompts_and_seeds_across_branches(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            items.write_text(json.dumps(row_for("Zebra xylophone yarn.", "z x y")) + "\n", encoding="utf-8")
            run(args_for(root, items, port, repair_sim="strategy1", repair_max_steps=3))
            item = read_jsonl(root / "out" / "per-item.jsonl")[0]
            repair = item["repair_sim"]
            cache = repair["shared_prompt_cache"]
            self.assertEqual(3, cache["misses"])
            self.assertEqual(3, cache["hits"])
            with Handler.state.lock:
                self.assertEqual(4, len(Handler.state.requests))
            for key in ("top3", "top5"):
                branch = repair["runs"][key]
                self.assertFalse(branch["success"])
                self.assertIn("fallback", branch)
                self.assertIn("fallback_rule", branch)
                self.assertEqual(
                    branch["repair_key_presses"] + branch["fallback_completion_presses"], branch["key_presses"]
                )
            self.assertEqual(
                [step["letters"] for step in repair["runs"]["top3"]["steps"]],
                [step["letters"] for step in repair["runs"]["top5"]["steps"]],
            )

    def test_keystroke_summary_reports_fallback_and_dead_end_counts(self) -> None:
        runs = [
            {
                "repair_sim": {
                    "runs": {
                        "top3": {
                            "success": True,
                            "success_step": 0,
                            "keystroke_saving": 0.5,
                            "key_presses": 4,
                            "actions": 5,
                        }
                    }
                }
            },
            {
                "repair_sim": {
                    "runs": {
                        "top3": {
                            "success": False,
                            "success_step": None,
                            "stop_reason": "no-repairable-difference",
                            "keystroke_saving": 0.1,
                            "key_presses": 9,
                            "fallback_completion_presses": 6,
                            "actions": 10,
                            "dead_end_features": ["digits"],
                        }
                    }
                }
            },
            {
                "repair_sim": {
                    "runs": {
                        "top3": {
                            "success": False,
                            "success_step": None,
                            "stop_reason": "step-limit",
                            "keystroke_saving": -0.2,
                            "key_presses": 12,
                            "fallback_completion_presses": 8,
                            "actions": 13,
                        }
                    }
                }
            },
        ]
        summary = summarize_strategy_run(runs, "top3")
        self.assertEqual(3, summary["items"])
        self.assertEqual(1, summary["successful"])
        self.assertAlmostEqual(1 / 3, summary["success_after_steps"]["0"])
        self.assertAlmostEqual(1 / 3, summary["success_after_steps"]["1_or_fewer"])
        self.assertAlmostEqual(1 / 3, summary["success_after_steps"]["2_or_fewer"])
        self.assertEqual(0.0, summary["success_after_steps"]["more_than_2"])
        self.assertAlmostEqual(
            (0.5 + 0.1 - 0.2) / 3, summary["mean_keystroke_saving_all_with_manual_fallback"]["mean"]
        )
        self.assertAlmostEqual(0.5, summary["mean_keystroke_saving_conditional_on_success"]["mean"])
        self.assertEqual(1, summary["no_repairable_difference"]["rows"])
        self.assertEqual(1, summary["no_repairable_difference"]["feature_counts_overlapping"]["digits"])
        self.assertEqual(14, summary["fallback_completion_presses"])


if __name__ == "__main__":
    unittest.main()
