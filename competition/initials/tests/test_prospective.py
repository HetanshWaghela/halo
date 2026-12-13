import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path

from competition.initials.evaluation.client import ChatClient
from competition.initials.evaluation.fresh import build_files, load_new_dialogs
from competition.initials.evaluation.jsonl import read_jsonl, write_json, write_jsonl
from competition.initials.evaluation.mock_server import serve
from competition.initials.evaluation.prospective import (
    AUTHORSHIP_CONDITIONS,
    authorship_generation_metrics,
    authorship_rows,
    build_prospective_inputs,
    memory_testset,
    paired_bootstrap_difference,
    replication_metrics,
    row_metrics,
    separating_prefixes,
    teacher_forced_metrics,
    verify_eval_manifest,
    verify_seal,
)
from competition.initials.evaluation.run import _generate_one, load_rows


def item(draws, ranked, row_id="row-1", letters="s m n", wording="new", near_duplicate=False):
    return {
        "id": row_id,
        "letters": letters,
        "wording": wording,
        "near_duplicate": near_duplicate,
        "draws": draws,
        "ranked": [{"text": text} for text in ranked],
    }


def write_sealed_fixture(root: Path):
    fresh = root / "submission" / "fresh"
    build = fresh / "build"
    build.mkdir(parents=True)
    rows = [
        {"id": "r0", "pair": "p1", "sentence": "surely we can go", "history": [{"speaker": "A", "text": "left"}]},
        {"id": "r1", "pair": "p1", "sentence": "speak with care going", "history": [{"speaker": "A", "text": "right"}]},
        {"id": "r2", "sentence": "hello there friend", "history": []},
    ]
    write_jsonl(build / "dialogs.jsonl", rows)
    write_jsonl(build / "context-diagnostic.jsonl", rows[:2])
    write_json(
        build / "context-pairs.json",
        {"schema": 1, "pairs": [{"pair": "p1", "ids": ["r0", "r1"], "letters": "s w c g"}], "pair_count": 1, "rows": 2},
    )
    write_json(build / "conversion-manifest.json", {"rows": 3, "context_rows": 2})
    (fresh / "ENTRIES.txt").write_text("fixture\n", encoding="utf-8")
    seal = {
        "schema": 1,
        "fresh_model_output_preexisting": False,
        "git_commit": "fixture",
        "rows": 3,
        "context_rows": 2,
        "context_pairs": 1,
    }
    for key, path in (
        ("entries", fresh / "ENTRIES.txt"),
        ("dialogs", build / "dialogs.jsonl"),
        ("context_diagnostic", build / "context-diagnostic.jsonl"),
        ("context_pairs_file", build / "context-pairs.json"),
        ("conversion_manifest", build / "conversion-manifest.json"),
    ):
        seal[key] = {"path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (fresh / "SEAL.json").write_text(json.dumps(seal), encoding="utf-8")
    return rows


class ProspectiveTest(unittest.TestCase):
    def test_separating_prefixes_uses_first_differing_word(self):
        result = separating_prefixes("support me today", "supply me today")
        self.assertEqual(0, result["slot_index"])
        self.assertEqual("suppo", result["left_prefix"])
        self.assertEqual("suppl", result["right_prefix"])

    def test_separating_prefixes_finds_two_character_split(self):
        result = separating_prefixes("surely we can go", "speak with care going")
        self.assertEqual("su", result["left_prefix"])
        self.assertEqual("sp", result["right_prefix"])

    def test_authorship_rows_cover_four_conditions_and_override_letters(self):
        pair = {
            "pair": "p1",
            "letters": "s w c g",
            "left": {"id": "l", "sentence": "surely we can go", "history": [{"speaker": "A", "text": "left"}]},
            "right": {"id": "r", "sentence": "speak with care going", "history": [{"speaker": "A", "text": "right"}]},
        }
        rows, scoring = authorship_rows([pair])
        self.assertEqual(8, len(rows))
        self.assertEqual(8, len(scoring))
        self.assertEqual(set(AUTHORSHIP_CONDITIONS), {row["condition"] for row in rows if row["side"] == "left"})
        left_override = next(row for row in rows if row["side"] == "left" and row["condition"] == "override")
        self.assertEqual("su w c g", left_override["letters"])
        self.assertEqual("right", left_override["history"][0][1])
        none_row = next(row for row in rows if row["side"] == "left" and row["condition"] == "none")
        self.assertEqual([], none_row["history"])

    def test_memory_testset_is_fictional_and_initial_aligned(self):
        document = memory_testset()
        self.assertEqual(8, len(document["scenarios"]))
        self.assertTrue(all(row["fictional"] for row in document["scenarios"]))
        self.assertIn("FICTIONAL", document["privacy_notice"])

    def test_row_metrics_distinguishes_first_raw_and_final_rank(self):
        metrics = row_metrics(
            item(["bad", "support me now", "supply me now", "support me now"], ["supply me now", "support me now"]),
            "support me now",
        )
        self.assertFalse(metrics["first_raw"])
        self.assertTrue(metrics["first3_raw"])
        self.assertTrue(metrics["top3_final"])
        self.assertFalse(metrics["top1_final"])
        self.assertTrue(metrics["pool_valid"])

    def test_replication_metrics_rates(self):
        output = replication_metrics(
            [item(["support me now"], ["support me now"], row_id="a", letters="s m n"), item(["bad"], [], row_id="b", letters="s m n")],
            {"a": "support me now", "b": "support me now"},
        )
        self.assertEqual(0.5, output["metrics"]["first_raw"]["rate"])

    def test_replication_metrics_reports_all_rows_and_the_real_strict_subset(self):
        output = replication_metrics(
            [
                item(["support me now"], ["support me now"], row_id="strict-row", letters="s m n"),
                item(["bad"], [], row_id="generic-row", letters="s m n", near_duplicate=True),
            ],
            {"strict-row": "support me now", "generic-row": "support me now"},
        )
        self.assertEqual([True, False], [row["strict"] for row in output["rows"]])
        all_rows = output["subsets"]["all_rows"]
        strict = output["subsets"]["strict_unseen_wording"]
        self.assertIn("all rows", all_rows["label"])
        self.assertIn("near_duplicate=false", strict["label"])
        self.assertEqual(2, all_rows["items"])
        self.assertEqual(0.5, all_rows["metrics"]["first_raw"]["rate"])
        self.assertEqual(1, strict["items"])
        self.assertEqual(1, strict["excluded_items"])
        self.assertEqual(1.0, strict["metrics"]["first_raw"]["rate"])

    def test_authorship_generation_metrics(self):
        specs = {
            "p1-left-own": {"pair": "p1", "side": "left", "condition": "own", "counterpart_target": "speak with care going"},
            "p1-left-swapped": {"pair": "p1", "side": "left", "condition": "swapped", "counterpart_target": "speak with care going"},
            "p1-left-override": {"pair": "p1", "side": "left", "condition": "override", "counterpart_target": "speak with care going"},
        }
        answers = {key: "surely we can go" for key in specs}
        items = [
            item(["surely we can go"], ["surely we can go"], "p1-left-own", "s w c g"),
            item(["speak with care going"], ["speak with care going"], "p1-left-swapped", "s w c g"),
            item(["surely we can go"], ["surely we can go"], "p1-left-override", "su w c g"),
        ]
        output = authorship_generation_metrics(items, answers, specs)
        self.assertEqual(1.0, output["own_context_recovery_top1"]["rate"])
        self.assertEqual(1.0, output["context_change_flips_correctly"]["rate"])
        self.assertEqual(1.0, output["override_restores_target_top1"]["rate"])
        self.assertEqual(0, output["letter_violations"]["invalid_draws"])


    def test_paired_bootstrap_recovers_constant_difference(self):
        cells = {}
        for seed in (42, 17):
            cells[("trained", seed)] = [
                {"id": "a1", "group": "a", "first_raw": True},
                {"id": "a2", "group": "a", "first_raw": False},
                {"id": "b1", "group": "b", "first_raw": True},
                {"id": "b2", "group": "b", "first_raw": False},
            ]
            cells[("base", seed)] = [
                {"id": "a1", "group": "a", "pool_valid": False},
                {"id": "a2", "group": "a", "pool_valid": False},
                {"id": "b1", "group": "b", "pool_valid": False},
                {"id": "b2", "group": "b", "pool_valid": False},
            ]
        result = paired_bootstrap_difference(cells, "trained", "first_raw", "base", "pool_valid", [42, 17], replicates=100)
        self.assertAlmostEqual(0.5, result["point_difference"])
        self.assertAlmostEqual(0.5, result["low"])
        self.assertAlmostEqual(0.5, result["high"])


    def test_build_prospective_inputs_from_sealed_fixture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_sealed_fixture(root)
            manifest = build_prospective_inputs(root, seed=7)
            self.assertEqual(3, manifest["main"]["rows"])
            self.assertEqual(8, manifest["authorship"]["rows"])
            self.assertTrue((root / manifest["main"]["model_input"]["path"]).is_file())
            self.assertFalse(Path(manifest["main"]["model_input"]["path"]).is_absolute())
            self.assertEqual(manifest, verify_eval_manifest(root))
            self.assertTrue((root / "submission" / "fresh" / "eval" / "authorship" / "scoring-input.jsonl").is_file())
            self.assertTrue((root / "submission" / "fresh" / "eval" / "memory-privacy-testset.json").is_file())

    def test_verify_seal_requires_context_pairs_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_sealed_fixture(root)
            seal_path = root / "submission" / "fresh" / "SEAL.json"
            seal = json.loads(seal_path.read_text(encoding="utf-8"))
            del seal["context_pairs_file"]
            seal_path.write_text(json.dumps(seal), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "context_pairs_file"):
                verify_seal(seal_path)

    def test_verify_eval_manifest_rejects_tampered_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_sealed_fixture(root)
            manifest = build_prospective_inputs(root, seed=7)
            input_path = root / manifest["main"]["model_input"]["path"]
            with input_path.open("a", encoding="utf-8") as handle:
                handle.write((input_path.read_text(encoding="utf-8").splitlines()[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "main.model_input hash mismatch"):
                verify_eval_manifest(root)

    def test_pair_identity_reaches_scored_items_as_one_bootstrap_cluster(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dialogs_path = root / "dialogs.jsonl"
            rows = [
                {"id": "r0", "pair": "p1", "sentence": "surely we can go", "history": [{"speaker": "A", "text": "left"}]},
                {"id": "r1", "pair": "p1", "sentence": "speak with care going", "history": [{"speaker": "A", "text": "right"}]},
            ]
            write_jsonl(dialogs_path, rows)
            self.assertEqual(["p1", "p1"], [row.get("pair") for row in load_new_dialogs(dialogs_path)])
            build_files(dialogs_path, root / "files", 7)
            input_path = root / "files" / "model-input.jsonl"
            answers_path = root / "files" / "hidden-answers.jsonl"
            eval_rows = load_rows(input_path, answers_path)
            self.assertEqual(["p1", "p1"], [row["pair"] for row in eval_rows])
            self.assertEqual(["p1", "p1"], [row["group"] for row in eval_rows])

            server = serve("127.0.0.1", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = ChatClient(f"http://127.0.0.1:{server.server_address[1]}", timeout=10.0)
                sampler = {"draws": 2, "temperature": 0.7, "top_p": 1.0, "top_k": None}
                items = [
                    _generate_one(row, client, "mock", "trained", 42, "filter", sampler, "plain", [], 0)
                    for row in eval_rows
                ]
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
            self.assertEqual(["p1", "p1"], [item["pair"] for item in items])
            self.assertEqual(["p1", "p1"], [item["group"] for item in items])
            answers = {str(answer["id"]): str(answer["answer"]) for answer in read_jsonl(answers_path)}
            scored_rows = replication_metrics(items, answers)["rows"]
            cells = {("trained", 42): scored_rows, ("base", 42): scored_rows}
            result = paired_bootstrap_difference(cells, "trained", "first_raw", "base", "first_raw", [42], replicates=5)
            self.assertEqual(2, len(scored_rows))
            self.assertEqual(1, result["clusters"])

    def test_teacher_forced_metrics(self):
        rows = [
            {"pair": "p", "side": "left", "condition": "own", "target": {"seqlogprob": -1}, "counterpart": {"seqlogprob": -2}},
            {"pair": "p", "side": "left", "condition": "swapped", "target": {"seqlogprob": -3}, "counterpart": {"seqlogprob": -1}},
            {"pair": "p", "side": "left", "condition": "override", "target": {"seqlogprob": -1}, "counterpart": {"seqlogprob": -4}},
        ]
        output = teacher_forced_metrics(rows)
        self.assertEqual(1.0, output["own_context_prefers_target"]["rate"])
        self.assertEqual(1.0, output["context_change_flips_correctly"]["rate"])
        self.assertEqual(1.0, output["override_prefers_target"]["rate"])


if __name__ == "__main__":
    unittest.main()
