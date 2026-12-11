import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluation.beam_runtime as beam_runtime
from competition.initials.evaluation.beam_runtime import BeamOptions
from competition.initials.evaluation.jsonl import write_jsonl
from competition.initials.scripts import modal_serve
from evaluation.beam_search import sequence_logprob
from evaluation.tests.test_beam_search import TinyTokenizer, tiny_model


def fixture_row() -> dict:
    return {
        "id": "row-1",
        "prompt": "Conversation so far:\nA: Hi.\n\nLetters: i n c",
        "target": "I need coffee.",
        "letters": "i n c",
        "group": "row-1",
        "source": "test",
        "split": "test",
        "noise": "clean",
        "wording": "new",
        "near_duplicate": False,
    }


def fake_result(constraint_letters: str, initial_hit: bool = False) -> dict:
    hit = "need" in constraint_letters or (initial_hit and constraint_letters == "i n c")
    fillers = [
        {"text": "I want coffee.", "rank": 2, "votes": 1, "letter_fit": 0, "first_draw": 1},
        {"text": "I need tea.", "rank": 3, "votes": 1, "letter_fit": 0, "first_draw": 2},
        {"text": "I want tea.", "rank": 4, "votes": 1, "letter_fit": 0, "first_draw": 3},
        {"text": "I need water.", "rank": 5, "votes": 1, "letter_fit": 0, "first_draw": 4},
    ]
    target_row = {"text": "I need coffee.", "rank": 1, "votes": 1, "letter_fit": 0, "first_draw": 0}
    ranked = [target_row, *fillers] if hit else [*fillers, target_row]
    for index, row in enumerate(ranked, 1):
        row["rank"] = index
    candidates = [dict(row) for row in ranked]
    return {
        "draws": [],
        "ranked": ranked,
        "candidates": candidates,
        "target_index": 0 if hit else -1,
        "pool": {
            "target_index": 0 if hit else -1,
            "target_in_pool": hit,
            "target_in_top3": hit,
            "target_in_pool_not_top3": False,
            "unique_candidates": len(candidates),
            "letter_valid_samples": 0,
            "letter_mismatch_samples": 0,
            "samples": 0,
        },
        "scoring": {
            "model": "test-system",
            "requests": 0,
            "batches": 0,
            "candidates": len(candidates),
            "prompt_tokens": 2,
            "completion_tokens": 8,
            "total_tokens": 10,
            "wall_seconds": 0.01,
        },
        "base_scoring": {"requests": 0, "candidates": 0, "wall_seconds": 0.0},
        "rank": {
            "mode": "seqlogprob",
            "mix_weight": 1.0,
            "fallback_to_freq": False,
            "score_candidates": False,
            "base_prior_weight": 0.0,
        },
        "decode": {"mode": "beam", "letter_mismatches": 0, "filter_fallback": False},
        "request": {
            "requests": 0,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "prompt_tokens_rendered": 2,
        },
        "agreement": {"first_votes": 0, "draws": 0, "band": "fewer"},
        "payload_seed": 0,
        "max_tokens": 40,
        "beam": {
            "beam_width": 32,
            "max_new_tokens": 40,
            "steps": 3,
            "finished_sequences": 2,
            "returned_candidates": 2,
            "tokens_processed": 10,
            "prompt_tokens": 2,
            "candidate_token_visits": 30,
            "wall_seconds": 0.01,
        },
    }


class BeamRuntimeTest(unittest.TestCase):
    def test_beam_request_runs_the_real_search_on_a_tiny_model(self):
        class PromptTinyTokenizer(TinyTokenizer):
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return str(messages[-1]["content"])

            def encode(self, text, add_special_tokens=False):
                return [2]

        tokenizer = PromptTinyTokenizer()
        model = tiny_model(tokenizer)
        session = beam_runtime.BeamSession(tokenizer, model, beam_runtime.torch.device("cpu"), "tiny")
        row = fixture_row()
        row["letters"] = "a c"
        result = beam_runtime.beam_request(
            row,
            "Conversation so far: (none)\n\nLetters: a c",
            "a c",
            session,
            BeamOptions(beam_width=4),
            [],
        )
        self.assertGreater(len(result["candidates"]), 0)
        first = result["candidates"][0]
        self.assertEqual("beam", result["decode"]["mode"])
        self.assertEqual(4, result["beam"]["beam_width"])
        self.assertEqual(0, result["pool"]["samples"])
        self.assertEqual(0, result["pool"]["letter_valid_samples"])
        self.assertEqual(0, result["pool"]["letter_mismatch_samples"])
        self.assertAlmostEqual(
            sequence_logprob(model, [2], first["beam_token_ids"]),
            first["adapter_seqlogprob"] if "adapter_seqlogprob" in first else first["seqlogprob"],
            delta=1e-4,
        )

    def test_cuda_requested_but_unavailable_fails_before_model_load(self):
        with (
            patch.object(beam_runtime.torch.cuda, "is_available", return_value=False),
            patch.object(beam_runtime, "load_model_and_tokenizer") as loader,
            self.assertRaisesRegex(RuntimeError, "CUDA is requested"),
        ):
            beam_runtime.BeamSession.load(None, "test-system", device="cuda:0")
        loader.assert_not_called()

    def test_word_repair_reruns_search_under_the_full_word_constraint(self):
        row = fixture_row()
        calls = []
        locked = []

        def fake_beam_request(row, prompt, constraint_letters, session, options, examples, exact_slots=None):
            calls.append(constraint_letters)
            locked.append(exact_slots)
            return fake_result(constraint_letters)

        session = type("Session", (), {"system": "test-system"})()
        with patch.object(beam_runtime, "beam_request", fake_beam_request):
            item = beam_runtime.generate_beam_item(row, session, 42, BeamOptions(repair_words=1), [])
        self.assertEqual(["i n c", "i need c"], calls)
        self.assertEqual([None, {1}], locked)
        self.assertEqual("need", item["repair"]["rounds"][0]["word"])
        self.assertEqual("I need coffee.", item["ranked"][0]["text"])
        self.assertTrue(item["scores"]["exact_words@1"])

    def test_strategy1_repair_uses_live_exact_search_constraints(self):
        row = fixture_row()
        calls = []

        def fake_beam_request(row, prompt, constraint_letters, session, options, examples, exact_slots=None):
            calls.append(constraint_letters)
            return fake_result(constraint_letters)

        session = type("Session", (), {"system": "test-system"})()
        with patch.object(beam_runtime, "beam_request", fake_beam_request):
            item = beam_runtime.generate_beam_item(
                row,
                session,
                42,
                BeamOptions(repair_sim="strategy1", repair_max_steps=1),
                [],
            )
        self.assertIn("repair_sim", item)
        self.assertEqual(1, item["repair_sim"]["max_steps"])
        self.assertTrue(any(call != "i n c" for call in calls), calls)

    def test_beam_panel_output_matches_grid_summary_reader(self):
        row = fixture_row()
        message_row = {
            "id": row["id"],
            "messages": [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["target"]},
            ],
            "meta": {
                "letters": row["letters"],
                "group": row["group"],
                "wording": row["wording"],
                "noise": row["noise"],
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "dev.jsonl"
            write_jsonl(input_path, [message_row])
            manifest = {
                "splits": {
                    "dev": {
                        "path": "dev.jsonl",
                        "sha256": modal_serve.sha256_file(input_path),
                        "rows": 1,
                    }
                },
                "artifacts": {},
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            panel = modal_serve.panel_input("dev", root, root)
            output = root / "out"

            def fake_beam_request(row, prompt, constraint_letters, session, options, examples, exact_slots=None):
                return fake_result(constraint_letters, initial_hit=True)

            session = type("Session", (), {"system": "test-system"})()
            with patch.object(beam_runtime, "beam_request", fake_beam_request):
                beam_runtime.evaluate_beam_panel(
                    panel,
                    output,
                    session,
                    42,
                    BeamOptions(),
                    None,
                    "",
                    [],
                    None,
                    "v1",
                    "m" * 64,
                )
            parsed = modal_serve.summarize_panel(panel, output / "summary.json")
            scored = (output / "scored-items.jsonl").read_text(encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "memory modes require"):
                beam_runtime.evaluate_beam_panel(
                    panel,
                    root / "missing-memory-out",
                    session,
                    42,
                    BeamOptions(memory_mode="prompt"),
                    None,
                    "",
                    [],
                    None,
                    "v1",
                    "m" * 64,
                )
        self.assertEqual(1, parsed["input"]["rows"])
        self.assertEqual(1.0, parsed["metrics"]["new"]["exact_words@1"]["rate"])
        self.assertIn('"beam_width":32', scored)

    def test_monotone_correction_reruns_search_with_raw_exact_slots_and_bans(self):
        row = fixture_row()
        row["target"] = "I need, coffee now."
        row["letters"] = "i n , c n"
        row["prompt"] = "Conversation so far:\nA: Hi.\n\nLetters: i n , c n"
        target = row["target"]
        initial_texts = [
            "I want, tea tonight.",
            "I want, coffee soon.",
            "I need, tea tonight.",
            target,
        ]
        calls = []
        locks = []
        bans = []

        def custom_result(constraint_letters, hit):
            result = fake_result(constraint_letters)
            texts = [target] if hit else initial_texts
            ranked = [
                {"text": text, "rank": index, "votes": 1, "letter_fit": 0, "first_draw": index - 1}
                for index, text in enumerate(texts, 1)
            ]
            result["ranked"] = ranked
            result["candidates"] = [dict(entry) for entry in ranked]
            return result

        def fake_beam_request(
            row,
            prompt,
            constraint_letters,
            session,
            options,
            examples,
            exact_slots=None,
            banned_texts=None,
            memory_entries=None,
        ):
            calls.append(constraint_letters)
            locks.append(exact_slots)
            bans.append(set(banned_texts or ()))
            hit = exact_slots == {0, 3} and "ne" in constraint_letters
            return custom_result(constraint_letters, hit)

        session = type("Session", (), {"system": "test-system"})()
        with patch.object(beam_runtime, "beam_request", fake_beam_request):
            item = beam_runtime.generate_beam_item(
                row,
                session,
                42,
                BeamOptions(correction_sim="monotone", correction_max_steps=3),
                [],
            )
        result = item["correction_sim"]
        self.assertTrue(result["success"])
        self.assertEqual([], result["regression_events"])
        self.assertEqual([], result["locked_word_violations"])
        self.assertEqual([], result["typed_letter_violations"])
        self.assertEqual([], result["rejected_returns"])
        self.assertIn({0, 3}, locks)
        self.assertTrue(any(banned for banned in bans[1:]), bans)
        self.assertNotIn(target, set().union(*bans[1:]) if len(bans) > 1 else set())
        self.assertEqual("i ne , coffee n", result["steps"][0]["letters"])

    def test_beam_panel_deadline_fires_when_a_row_finishes_late(self):
        row = fixture_row()
        message_row = {
            "id": row["id"],
            "messages": [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["target"]},
            ],
            "meta": {"letters": row["letters"], "group": row["group"], "wording": row["wording"]},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "rows.jsonl"
            write_jsonl(input_path, [message_row])
            panel = {
                "panel": "dev",
                "path": input_path,
                "sha256": modal_serve.sha256_file(input_path),
                "rows": 1,
                "source": "test",
                "version": "v1",
            }

            def slow_generate(*args, **kwargs):
                beam_runtime.time.sleep(0.03)
                return {}

            session = type("Session", (), {"system": "test-system"})()
            with (
                patch.object(beam_runtime, "generate_beam_item", slow_generate),
                self.assertRaisesRegex(beam_runtime.EvaluationDeadlineExceeded, "row 1/1 completion"),
            ):
                beam_runtime.evaluate_beam_panel(
                    panel,
                    root / "out",
                    session,
                    42,
                    BeamOptions(),
                    None,
                    "",
                    [],
                    None,
                    "v1",
                    "m" * 64,
                    deadline=beam_runtime.time.monotonic() + 0.01,
                )
            self.assertFalse((root / "out" / "summary.json").exists())

    def test_panel_row_failure_is_recorded_and_the_panel_continues(self):
        row = fixture_row()
        rows = []
        for suffix in ("bad", "good"):
            rows.append(
                {
                    "id": f"row-{suffix}",
                    "messages": [
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": row["target"]},
                    ],
                    "meta": {
                        "letters": row["letters"],
                        "group": f"row-{suffix}",
                        "source": "test",
                        "split": "test",
                        "noise": "clean",
                        "wording": "new",
                    },
                }
            )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "rows.jsonl"
            write_jsonl(input_path, rows)
            panel = {
                "panel": "dev",
                "path": input_path,
                "sha256": modal_serve.sha256_file(input_path),
                "rows": 2,
                "source": "test",
                "version": "v1",
            }

            def fake_beam_request(row, prompt, constraint_letters, session, options, examples, **kwargs):
                if row["id"] == "row-bad":
                    raise ValueError("row blew up")
                return fake_result(constraint_letters, initial_hit=True)

            session = type("Session", (), {"system": "test-system"})()
            with patch.object(beam_runtime, "beam_request", fake_beam_request):
                beam_runtime.evaluate_beam_panel(
                    panel,
                    root / "out",
                    session,
                    42,
                    BeamOptions(),
                    None,
                    "",
                    [],
                    None,
                    "v1",
                    "m" * 64,
                )
            items = [json.loads(line) for line in (root / "out" / "per-item.jsonl").read_text().splitlines()]
            summary = json.loads((root / "out" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(["row-bad", "row-good"], [item["id"] for item in items])
        self.assertTrue(items[0]["failed"])
        self.assertIn("row blew up", items[0]["error"])
        self.assertNotIn("error", items[1])
        self.assertEqual(1, summary["failed_rows"]["count"])
        self.assertEqual("row-bad", summary["failed_rows"]["rows"][0]["id"])
        self.assertEqual(2, summary["scores"]["all"]["items"])
        self.assertEqual(1, summary["scores"]["all"]["exact_words@1"]["hits"])

    def test_embedded_memory_rows_are_materialized_and_scoped_by_profile(self):
        row = fixture_row()
        row["target"] = "I want to Olive Garden."
        row["letters"] = "i w t o g"
        row["prompt"] = "Conversation so far: (none)\n\nLetters: i w t o g"
        message_row = {
            "id": row["id"],
            "messages": [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["target"]},
            ],
            "meta": {
                "letters": row["letters"],
                "group": row["group"],
                "wording": row["wording"],
                "noise": row["noise"],
                "memory": {
                    "profile": "row-1",
                    "entries": [{"text": "Olive Garden", "kind": "name", "role": "target"}],
                },
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "name-rows.jsonl"
            write_jsonl(input_path, [message_row])
            manifest = {
                "splits": {
                    "name-rows": {
                        "path": "name-rows.jsonl",
                        "sha256": modal_serve.sha256_file(input_path),
                        "rows": 1,
                    }
                },
                "artifacts": {},
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            panel = {
                "panel": "name-rows",
                "path": input_path,
                "sha256": modal_serve.sha256_file(input_path),
                "rows": 1,
                "source": "test",
                "version": "v1",
            }
            output = root / "out"
            seen_memory = []

            def fake_beam_request(
                row, prompt, constraint_letters, session, options, examples, exact_slots=None, **kwargs
            ):
                seen_memory.append(kwargs.get("memory_entries"))
                return fake_result(constraint_letters, initial_hit=True)

            session = type("Session", (), {"system": "test-system"})()
            with patch.object(beam_runtime, "beam_request", fake_beam_request):
                beam_runtime.evaluate_beam_panel(
                    panel,
                    output,
                    session,
                    42,
                    BeamOptions(memory_mode="both", memory_bonus=1.0),
                    None,
                    "",
                    [],
                    None,
                    "v1",
                    "m" * 64,
                )
            self.assertTrue((output / "memory-store.json").is_file())
            self.assertEqual("Olive Garden", seen_memory[0][0]["text"])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual("both", summary["memory"]["mode"])
        self.assertTrue(summary["memory"]["store_sha256"])


if __name__ == "__main__":
    unittest.main()
