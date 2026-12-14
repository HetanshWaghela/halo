import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from competition.initials.evaluation import run as evaluation_run
from competition.initials.evaluation.jsonl import write_json, write_jsonl
from competition.initials.evaluation.prospective import paired_bootstrap_difference
from competition.initials.scripts import modal_serve
from competition.initials.scripts.analyze_prospective import (
    BASE_MODEL,
    BASE_MODEL_REVISION,
    fresh_fixed_sequence_results,
    validate_scored_evidence_binding,
)
from competition.initials.tests.test_analyze_prospective import (
    TAIL_ADAPTER_PATH,
    TRAINED_TAG,
    analyze_with_exposure,
    declared_sampler,
    input_row,
    scored_item,
    write_analysis_fixture,
)


class StrictSingleRequestTest(unittest.TestCase):
    class Client:
        def __init__(self, choices):
            self.choices = choices
            self.payloads = []

        def chat_completion(self, payload):
            self.payloads.append(dict(payload))
            return {
                "choices": self.choices[: int(payload.get("n", len(self.choices)))],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                "prompt_text": "prompt",
                "prompt_token_ids": [1],
            }

    @staticmethod
    def payload(draws=128):
        return {
            "model": "mock",
            "messages": [{"role": "user", "content": "prompt"}],
            "n": draws,
            "seed": 42,
            "temperature": 1.0,
            "top_p": 1.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    @staticmethod
    def choices(count):
        return [
            {"index": index, "message": {"role": "assistant", "content": f"draw {index}"}, "finish_reason": "stop"}
            for index in range(count)
        ]

    def test_short_first_response_stops_with_zero_extra_requests(self):
        client = self.Client(self.choices(127))
        with self.assertRaisesRegex(RuntimeError, "expected exactly 128"):
            evaluation_run.completion_draws(client, self.payload(), 128, strict_single_request=True)
        self.assertEqual(1, len(client.payloads))
        self.assertEqual(128, client.payloads[0]["n"])

    def test_reversed_or_missing_finish_metadata_is_not_reinterpreted(self):
        for label, choices, pattern in (
            ("reversed", list(reversed(self.choices(128))), "choice indexes"),
            ("missing-finish", [{**row, "finish_reason": ""} for row in self.choices(128)], "finish metadata"),
        ):
            with self.subTest(label):
                client = self.Client(choices)
                with self.assertRaisesRegex(RuntimeError, pattern):
                    evaluation_run.completion_draws(client, self.payload(), 128, strict_single_request=True)
                self.assertEqual(1, len(client.payloads))

    def test_historical_nonstrict_mode_still_completes_a_short_response(self):
        first = self.choices(120)
        client = self.Client(first)
        draws, info = evaluation_run.completion_draws(client, self.payload(), 128, strict_single_request=False)
        self.assertEqual(128, len(draws))
        self.assertEqual(2, len(client.payloads))
        self.assertTrue(info["batched"])

    def test_modal_command_propagates_strict_only_when_requested(self):
        panel = {"panel": "fresh-main", "path": Path("input"), "sha256": "0" * 64, "rows": 1}
        plain = modal_serve.evaluation_command(panel, "model", "http://x", Path("out"))
        strict = modal_serve.evaluation_command(panel, "model", "http://x", Path("out"), strict_single_request=True)
        self.assertNotIn("--strict-single-request", plain)
        self.assertIn("--strict-single-request", strict)


class AttemptMarkerTest(unittest.TestCase):
    def test_attempt_marker_is_atomic_durable_metadata_and_refuses_a_second_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(modal_serve, "RESULTS_ROOT", root):
                first = modal_serve.acquire_fresh_generation_attempt("run-one", "c" * 40, "sha256:image", "a" * 64)
                self.assertEqual("run-one", first["run_name"])
                self.assertEqual("c" * 40, first["commit"])
                self.assertEqual("sha256:image", first["image_digest"])
                self.assertEqual("a" * 64, first["fresh_seal_sha256"])
                self.assertEqual("acquired_before_generation", first["state"])
                self.assertIn("T", first["utc_time"])
                self.assertEqual(root / "fresh-real-generation-attempt.json", modal_serve.fresh_generation_attempt_marker_path())
                with self.assertRaisesRegex(modal_serve.FreshGenerationAttemptRefused, "refusing another real pass"):
                    modal_serve.acquire_fresh_generation_attempt("run-two", "d" * 40, "sha256:other", "a" * 64)

    def test_evaluate_grid_writes_terminal_refusal_before_generation(self):
        entries = modal_serve.load_grid(modal_serve.REPO_ROOT / "competition/initials/evaluation/grids/fresh-prospective-replication-authorship.grid.json")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results"
            grid_root = root / "grid"
            with mock.patch.object(modal_serve, "RESULTS_ROOT", results):
                modal_serve.acquire_fresh_generation_attempt("first-real", "c" * 40, "digest", modal_serve.EXPECTED_FRESH_SEAL_SHA256)

                class Server:
                    def __enter__(self):
                        return "http://127.0.0.1:8123"

                    def __exit__(self, *_args):
                        return False

                with (
                    mock.patch.object(modal_serve.os, "chdir"),
                    mock.patch.object(modal_serve, "VOLUME_ROOT", root / "volume"),
                    mock.patch.object(
                        modal_serve,
                        "resolve_model",
                        side_effect=lambda value: {
                            "kind": "base",
                            "tag": "base",
                            "served_model": modal_serve.BASE_MODEL,
                            "adapter": None,
                            "spec": value,
                        }
                        if value == "base"
                        else {
                            "kind": "adapter",
                            "tag": "friday-instruction-tail-checkpoint-1024",
                            "served_model": "friday-instruction-tail-checkpoint-1024",
                            "adapter": Path(value),
                            "spec": value,
                        },
                    ),
                    mock.patch.object(modal_serve, "create_fresh_result_root", return_value=grid_root),
                    mock.patch.object(modal_serve, "prepare_grid_data", return_value={"v3": root / "processed"}),
                    mock.patch.object(modal_serve, "grid_adapters", return_value=([], 64)),
                    mock.patch.object(modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}),
                    mock.patch.object(modal_serve, "verify_candidate_adapter_file", return_value=None),
                    mock.patch.object(modal_serve, "vllm_server", return_value=Server()),
                    mock.patch.object(modal_serve, "verify_fresh_postsmoke_preflight", return_value={"ok": True}),
                    mock.patch.object(
                        modal_serve,
                        "fresh_grid_training_selection",
                        return_value={"files": [], "recipe": "synthetic", "recipe_known": True},
                    ),
                    mock.patch.object(modal_serve, "run_fresh_smoke_gate", return_value={"enabled": True}),
                    mock.patch.object(modal_serve, "run_grid_entries") as run_entries,
                    mock.patch.object(modal_serve, "billing_record"),
                    mock.patch.object(modal_serve.volume, "commit"),
                ):
                    document = modal_serve.evaluate_grid.local(
                        entries,
                        "second-real",
                        "commit",
                        "digest",
                        hard_cap_minutes=1.0,
                        fresh_manifest={"sealed": True},
                        no_nominee=True,
                        fresh_seal_pin=True,
                        attempt_claims=mock.Mock(),
                    )
            run_entries.assert_not_called()
            self.assertEqual("failed", document["status"])
            self.assertEqual("fresh_generation_attempt_refused", document["failure"]["reason"])
            self.assertFalse(document["failure"]["fresh_generation_started"])
            self.assertTrue((grid_root / "grid-attempt-refused.json").is_file())

    def test_smoke_only_mode_does_not_acquire_the_real_attempt_marker(self):
        self.assertTrue(hasattr(modal_serve.evaluate_fresh_smoke_only, "local"))
        source = Path(modal_serve.__file__).read_text(encoding="utf-8")
        smoke_body = source.split("def evaluate_fresh_smoke_only", 1)[1].split("@app.function", 1)[0]
        self.assertNotIn("acquire_fresh_generation_attempt", smoke_body)

    def test_hard_cap_interruption_records_the_in_flight_entry_before_reraising(self):
        entry = {
            "position": 1,
            "entry_index": 0,
            "repeat_index": 0,
            "seed": 42,
            "output_tag": "interrupted",
            "panels": ["fresh-main"],
            "general": False,
            "options": {},
            "data_version": "v3",
            "model": "base",
            "repeats": 1,
            "repeat_number": 1,
        }
        receipt = []

        def interrupted(*_args, **_kwargs):
            raise modal_serve.EvaluationDeadlineExceeded("evaluation hard time cap fired inside row generation")

        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(modal_serve, "run_evaluation_entry", side_effect=interrupted),
            self.assertRaisesRegex(modal_serve.EvaluationDeadlineExceeded, "hard time cap"),
        ):
            modal_serve.run_grid_entries(
                [entry],
                "http://unused",
                Path(temporary),
                {"v3": Path(temporary)},
                "run",
                "c" * 40,
                "digest",
                entry_times_out=receipt,
            )
        self.assertEqual(1, len(receipt))
        self.assertEqual("interrupted", receipt[0]["tag"])
        self.assertTrue(receipt[0]["interrupted_in_flight"])
        self.assertIn("hard time cap", receipt[0]["error"])


class AnalyzerEvidenceMutationTest(unittest.TestCase):
    def run_mutation(self, mutate, pattern):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            mutate(artifacts)
            with self.assertRaisesRegex(ValueError, pattern):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    @staticmethod
    def first_summary(artifacts):
        for path in artifacts.rglob("summary.json"):
            if "smoke" in path.parts or path.parent.name != "fresh-main":
                continue
            if json.loads(path.read_text(encoding="utf-8")).get("model") == TRAINED_TAG:
                return path
        raise AssertionError("no tail fresh-main summary")

    @staticmethod
    def first_scored(artifacts):
        return next(
            path
            for path in artifacts.rglob("scored-items.jsonl")
            if "smoke" not in path.parts and path.parent.name == "fresh-main"
        )

    def mutate_summary(self, artifacts, edit):
        path = self.first_summary(artifacts)
        summary = json.loads(path.read_text(encoding="utf-8"))
        edit(summary)
        write_json(path, summary)

    def mutate_item(self, artifacts, edit):
        path = self.first_scored(artifacts)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        edit(rows[0])
        write_jsonl(path, rows)

    def test_field_mutations_fail_closed(self):
        cases = [
            ("target hash", lambda artifacts: self.mutate_item(artifacts, lambda row: row.update({"target_sha256": "0" * 64})), "target hash"),
            ("group", lambda artifacts: self.mutate_item(artifacts, lambda row: row.update({"group": "wrong-group"})), "group or pair"),
            ("pair", lambda artifacts: self.mutate_item(artifacts, lambda row: row.update({"pair": "wrong-pair"})), "group or pair"),
            ("prompt hash", lambda artifacts: self.mutate_item(artifacts, lambda row: row.update({"prompt_sha256": "0" * 64})), "prompt hash"),
            ("item sampler", lambda artifacts: self.mutate_item(artifacts, lambda row: row["sampler"].update({"temperature": 0.7})), "item sampler"),
            ("request count", lambda artifacts: self.mutate_item(artifacts, lambda row: row["draw_request"].update({"requests": 2})), "one-request"),
            ("batched", lambda artifacts: self.mutate_item(artifacts, lambda row: row["draw_request"].update({"batched": True})), "one-request"),
            ("receipt seed", lambda artifacts: self.mutate_item(artifacts, lambda row: row["draw_request"].update({"seed": 43})), "one-request"),
            ("finish metadata", lambda artifacts: self.mutate_item(artifacts, lambda row: row["draw_request"].update({"finish_reasons": ["stop"] * 127})), "one-request"),
            ("prompt variant", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["prompt"].update({"variant": "instructed"})), "prompt, decode and rank"),
            ("decode", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["decode"].update({"mode": "free"})), "prompt, decode and rank"),
            ("rank", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["rank"].update({"mode": "freq"})), "prompt, decode and rank"),
            ("sampler temperature", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["sampler"].update({"temperature": 0.7})), "sampler configuration"),
            ("sampler top-p", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["sampler"].update({"top_p": 0.9})), "sampler configuration"),
            ("sampler seed", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["sampler"].update({"seed": 43})), "sampler configuration"),
            ("thinking on", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["sampler"]["extra_body"]["chat_template_kwargs"].update({"enable_thinking": True})), "sampler configuration"),
            ("base revision", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["base_model"].update({"revision": "0" * 40})), "base model revision"),
            ("tail fingerprint", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["adapter"].update({"weight_sha256": "0" * 64})), "unknown trained adapter|fingerprint"),
            ("tail path", lambda artifacts: self.mutate_summary(artifacts, lambda summary: summary["adapter"].update({"path": "/wrong"})), "fingerprint"),
        ]
        for label, mutate, pattern in cases:
            with self.subTest(label):
                self.run_mutation(mutate, pattern)

    def test_grid_terminal_mutations_fail_closed(self):
        cases = [
            ("status", lambda grid: grid.update({"status": "failed"}), "status"),
            ("stopped", lambda grid: grid.update({"stopped": {"reason": "hard_time_cap"}}), "incomplete or failed"),
            ("failure", lambda grid: grid.update({"failure": {"reason": "failed"}}), "incomplete or failed"),
            ("failed entries", lambda grid: grid.update({"failed_entries": ["entry"]}), "incomplete or failed"),
            ("auxiliary", lambda grid: grid.update({"auxiliary": {"ok": False}}), "auxiliary"),
        ]
        for label, edit, pattern in cases:
            with self.subTest(label):
                def mutate(artifacts, edit=edit):
                    path = artifacts / "grid-summary.json"
                    grid = json.loads(path.read_text(encoding="utf-8"))
                    edit(grid)
                    write_json(path, grid)
                self.run_mutation(mutate, pattern)

    def test_strict_cluster_shape_requires_136_clusters_and_100_singletons(self):
        def rows_and_items(singletons):
            input_rows = []
            items = []
            answers = {}
            for index in range(172):
                row_id = f"row-{index}"
                group = row_id if index < singletons else f"pair{(index - singletons) // 2}"
                pair = "" if index < singletons else group
                input_rows.append(input_row(row_id, "a", group=group, pair=pair))
                item = scored_item(row_id, "a", "answer", seed=42, group=group, pair=pair)
                items.append(item)
                answers[row_id] = "answer"
            return input_rows, items, answers

        input_rows, items, answers = rows_and_items(100)
        run = {
            "prompt_variant": "plain",
            "decode": "filter",
            "rank": "seqlogprob",
            "adapter": {
                "path": TAIL_ADAPTER_PATH,
                "config_sha256": "d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410",
                "weight_sha256": "7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560",
            },
            "model": "tail-model",
            "base_model": {"model": BASE_MODEL, "revision": BASE_MODEL_REVISION},
            "sampler": declared_sampler(42),
            "items": items,
        }
        validate_scored_evidence_binding(
            {("tail", 42, "fresh-main"): run}, input_rows, [], answers, {}, strict_sealed_shape=True
        )
        bad_input, bad_items, bad_answers = rows_and_items(101)
        bad_run = dict(run, items=bad_items)
        with self.assertRaisesRegex(ValueError, "136 clusters and 100 singletons|expected 136 and 100"):
            validate_scored_evidence_binding(
                {("tail", 42, "fresh-main"): bad_run}, bad_input, [], bad_answers, {}, strict_sealed_shape=True
            )


class IntegerBootstrapTest(unittest.TestCase):
    def test_exact_zero_lower_bound_cannot_pass(self):
        tail_bits = '101110111010011000111101001010101001100000101010101000100110101010110010111000101111111111001000101100000100001111101001000111111101110111010101101011101110111100011101001110101001111111100100100000000010110010001111101010001000110101110100001111010001101110011000111011110011011000000101010010110011110001011001000101101110110100110111100011001111001110100110010111010000111101011011011010001110110000001011110101101111011111101101010011001101000010000000100001110011011001100101111001110010010011010011101101011000'
        base_bits = '110000010100111011011000101000110101101010101001101001000011101001000111111110101010100100001000110110010110000011100110011111011000010110110110010010101111001100111001000110111101101101110011110000001100110010011111000010111000000000010001000000100000111100111000111110000110110011000000100000100010111110111100100111101111110010100010011011000111101110100100011011010100101010000110010110101010100111011111100010101101010100101100010000000011001011100011111000110011101101000100011001011010011010110011001101001110'
        groups = np.r_[np.arange(100), np.repeat(np.arange(100, 136), 2)]
        cells = {}
        for name, bits in (("tail", tail_bits), ("four-shot-base", base_bits), ("constrained-base", base_bits)):
            for seed_index, seed in enumerate((42, 17, 73)):
                hits = [char == "1" for char in bits[172 * seed_index : 172 * (seed_index + 1)]]
                cells[name, seed] = [
                    {"id": str(index), "group": str(groups[index]), "first_raw": hit, "top3_final": hit, "pool_valid": hit}
                    for index, hit in enumerate(hits)
                ]
        boot = paired_bootstrap_difference(cells, "tail", "top3_final", "four-shot-base", "top3_final", [42, 17, 73])
        self.assertEqual(0.0, boot["low"])
        step = fresh_fixed_sequence_results(cells)[0]
        self.assertEqual(0.0, step["endpoints_95"]["low"])
        self.assertEqual("fail", step["decision"])


if __name__ == "__main__":
    unittest.main()
