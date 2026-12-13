import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from competition.initials.evaluation import run as evaluation_run
from competition.initials.evaluation.jsonl import sha256_file, sha256_text, write_jsonl
from competition.initials.evaluation.prospective import (
    EXPECTED_FRESH_SEAL_SHA256,
    verify_fresh_eval_content,
    verify_seal,
    verify_seal_pin,
)
from competition.initials.scripts import modal_serve
from competition.initials.scripts.analyze_prospective import FRESH_FIXED_SEQUENCE
from competition.initials.tests.test_analyze_prospective import analyze_with_exposure, write_analysis_fixture

GRID_PATH = Path("competition/initials/evaluation/grids/fresh-prospective-replication-authorship.grid.json")


def no_nominee_entries():
    return modal_serve.load_grid(GRID_PATH)


def write_strict_eval_fixture(root: Path, omit_authorship_side: bool = False) -> None:
    eval_root = root / "submission" / "fresh" / "eval"
    main_rows = []
    main_answers = []
    for index in range(172):
        if index < 100:
            row_id = f"single-{index}"
            meta = {"group": row_id}
        else:
            pair_index = (index - 100) // 2
            row_id = f"pair-{pair_index}-{(index - 100) % 2}"
            meta = {"group": f"pair-{pair_index}", "pair": f"pair-{pair_index}"}
        target = f"synthetic target {index}"
        main_rows.append({"id": row_id, "messages": [{"role": "user", "content": "prompt"}], "meta": meta})
        main_answers.append({"id": row_id, "answer": target, "answer_sha256": sha256_text(target)})

    authorship_rows = []
    authorship_answers = []
    scoring_rows = []
    for pair in range(36):
        for side in ("left", "right"):
            if omit_authorship_side and pair == 0 and side == "right":
                continue
            for condition in ("own", "none", "swapped", "override"):
                row_id = f"pair-{pair}-{side}-{condition}"
                target = f"authorship target {pair} {side}"
                counterpart_side = "right" if side == "left" else "left"
                counterpart = f"authorship target {pair} {counterpart_side}"
                authorship_rows.append(
                    {
                        "id": row_id,
                        "messages": [{"role": "user", "content": "prompt"}],
                        "meta": {"pair": f"pair-{pair}", "side": side, "condition": condition},
                    }
                )
                authorship_answers.append({"id": row_id, "answer": target, "answer_sha256": sha256_text(target)})
                scoring_rows.append(
                    {
                        "id": row_id,
                        "pair": f"pair-{pair}",
                        "side": side,
                        "condition": condition,
                        "letters": "a",
                        "target": target,
                        "counterpart_target": counterpart,
                    }
                )
    for panel, rows, answers in (
        ("main", main_rows, main_answers),
        ("authorship", authorship_rows, authorship_answers),
    ):
        directory = eval_root / panel
        directory.mkdir(parents=True, exist_ok=True)
        write_jsonl(directory / "model-input.jsonl", rows)
        write_jsonl(directory / "hidden-answers.jsonl", answers)
    write_jsonl(eval_root / "authorship" / "scoring-input.jsonl", scoring_rows)


class NoNomineeGridTest(unittest.TestCase):
    def test_final_grid_is_valid_and_entry_mutations_fail(self):
        entries = no_nominee_entries()
        modal_serve.validate_no_nominee_fresh_grid(entries)
        with self.assertRaisesRegex(ValueError, "exactly three"):
            modal_serve.validate_no_nominee_fresh_grid(entries[:-1])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            modal_serve.validate_no_nominee_fresh_grid([entries[0], dict(entries[0]), entries[1]])
        extra = dict(entries[1])
        extra["options"] = dict(extra["options"], prompt_variant="plain")
        with self.assertRaisesRegex(ValueError, "extra or dummy|exactly three"):
            modal_serve.validate_no_nominee_fresh_grid(entries + [extra])

    def test_candidate_is_refused_under_no_nominee(self):
        entries = no_nominee_entries()
        candidate = dict(entries[0])
        candidate["model"] = "candidate"
        with self.assertRaisesRegex(ValueError, "candidate is not allowed|exactly three"):
            modal_serve.validate_no_nominee_fresh_grid(entries + [candidate])
        with self.assertRaisesRegex(ValueError, "candidate is not allowed"):
            modal_serve.validate_no_nominee_fresh_grid([entries[0], candidate, entries[1]])

    def test_smoke_and_auxiliary_layouts_need_no_candidate(self):
        expanded = modal_serve.expand_grid_entries(no_nominee_entries())
        selected = modal_serve.select_fresh_smoke_entries(expanded, no_nominee=True)
        self.assertEqual({"tail-filter-seqlogprob", "base-filter-seqlogprob", "base-regex"}, set(selected))
        output = {
            "enabled": True,
            "teacher_forced": [{"system": "tail"}, {"system": "four-shot-base"}],
            "errors": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for system in ("tail", "four-shot-base"):
                target = root / "auxiliary" / "teacher-forced" / system
                target.mkdir(parents=True)
                (target / "teacher-forced-scores.jsonl").touch()
                (target / "teacher-forced-summary.json").touch()
            self.assertEqual([], modal_serve.fresh_auxiliary_output_problems(output, root, no_nominee=True))

    def test_prepare_launch_requires_and_forwards_the_seal_pin_before_spawn(self):
        with mock.patch.object(modal_serve, "verify_fresh_launch_preconditions", return_value={"sealed": True}) as verify:
            entries, manifest = modal_serve.prepare_grid_launch(
                GRID_PATH,
                modal_serve.REPO_ROOT,
                no_nominee=True,
                fresh_seal_sha256=EXPECTED_FRESH_SEAL_SHA256,
            )
        self.assertEqual(3, len(entries))
        self.assertEqual({"sealed": True}, manifest)
        verify.assert_called_once_with(modal_serve.REPO_ROOT, fresh_seal_sha256=EXPECTED_FRESH_SEAL_SHA256)
        with (
            mock.patch.object(modal_serve, "verify_fresh_launch_preconditions") as verify,
            self.assertRaisesRegex(ValueError, "--fresh-seal-sha256 is required"),
        ):
            modal_serve.prepare_grid_launch(GRID_PATH, modal_serve.REPO_ROOT, no_nominee=True)
        verify.assert_not_called()

    def test_grid_entrypoint_rejects_candidate_args_and_forwards_no_nominee_remote_flags(self):
        with (
            mock.patch.object(modal_serve, "repo_commit", return_value="commit"),
            mock.patch.object(modal_serve, "image_digest", return_value="digest"),
            self.assertRaisesRegex(ValueError, "exclusive with every candidate argument"),
        ):
            modal_serve.main.info.raw_f(
                mode="grid",
                grid=str(GRID_PATH),
                run_name="fresh-test",
                hard_cap_minutes=75.0,
                no_nominee=True,
                candidate_run_name="candidate",
            )

        document = {"entries": [], "failed_entries": [], "exit_code": 0, "billed_seconds": 1}
        entries = no_nominee_entries()
        with (
            mock.patch.object(modal_serve, "repo_commit", return_value="commit"),
            mock.patch.object(modal_serve, "image_digest", return_value="digest"),
            mock.patch.object(modal_serve, "prepare_grid_launch", return_value=(entries, {"sealed": True})),
            mock.patch.object(modal_serve, "spawn_capped_function", return_value=object()) as spawn,
            mock.patch.object(modal_serve, "wait_for_detached_call", return_value=document),
            mock.patch.object(modal_serve, "print_grid_summary"),
        ):
            modal_serve.main.info.raw_f(
                mode="grid",
                grid=str(GRID_PATH),
                run_name="fresh-test",
                hard_cap_minutes=75.0,
                no_nominee=True,
                fresh_seal_sha256=EXPECTED_FRESH_SEAL_SHA256,
            )
        self.assertTrue(spawn.call_args.kwargs["no_nominee"])
        self.assertTrue(spawn.call_args.kwargs["fresh_seal_pin"])
        self.assertEqual({"sealed": True}, spawn.call_args.kwargs["fresh_manifest"])

    def test_wrong_or_resealed_seal_fails(self):
        with self.assertRaisesRegex(ValueError, "pinned reporting seal"):
            modal_serve.validate_fresh_seal_argument("0" * 64)
        with tempfile.TemporaryDirectory() as temporary:
            seal = Path(temporary) / "SEAL.json"
            seal.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match the pinned fresh seal"):
                verify_seal_pin(seal, EXPECTED_FRESH_SEAL_SHA256)

    def test_a_different_internally_consistent_seal_fails_the_pin(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            build = root / "submission" / "fresh" / "build"
            build.mkdir(parents=True)
            files = {}
            for key, name in (
                ("entries", "ENTRIES.txt"),
                ("dialogs", "dialogs.jsonl"),
                ("context_diagnostic", "context-diagnostic.jsonl"),
                ("context_pairs_file", "context-pairs.json"),
                ("conversion_manifest", "conversion-manifest.json"),
            ):
                path = build / name
                path.write_text(f"synthetic {key}\n", encoding="utf-8")
                files[key] = {"path": f"submission/fresh/build/{name}", "sha256": sha256_file(path)}
            seal_path = root / "submission" / "fresh" / "SEAL.json"
            seal_path.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "fresh_model_output_preexisting": False,
                        "git_commit": "0" * 40,
                        "rows": 172,
                        **files,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(172, verify_seal(seal_path)["rows"])
            with self.assertRaisesRegex(ValueError, "does not match the pinned fresh seal"):
                verify_seal_pin(seal_path, EXPECTED_FRESH_SEAL_SHA256)

    def test_missing_authorship_pair_side_fails_strict_preflight(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_strict_eval_fixture(root, omit_authorship_side=True)
            eval_root = root / "submission" / "fresh" / "eval"
            with self.assertRaisesRegex(ValueError, "pair side|row or pair grouping"):
                verify_fresh_eval_content(
                    eval_root / "main" / "model-input.jsonl",
                    eval_root / "main" / "hidden-answers.jsonl",
                    eval_root / "authorship" / "model-input.jsonl",
                    eval_root / "authorship" / "hidden-answers.jsonl",
                    eval_root / "authorship" / "scoring-input.jsonl",
                    strict_sealed_shape=True,
                )

    def test_scoring_target_or_counterpart_hash_mismatch_fails_strict_preflight(self):
        for label, edit, pattern in (
            ("target", lambda row: row.update({"target": "changed target"}), "scoring target hash"),
            ("counterpart", lambda row: row.update({"counterpart_target": "changed counterpart"}), "counterpart target hash"),
        ):
            with self.subTest(label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                write_strict_eval_fixture(root)
                eval_root = root / "submission" / "fresh" / "eval"
                scoring_path = eval_root / "authorship" / "scoring-input.jsonl"
                rows = [json.loads(line) for line in scoring_path.read_text(encoding="utf-8").splitlines() if line]
                edit(rows[0])
                write_jsonl(scoring_path, rows)
                with self.assertRaisesRegex(ValueError, pattern):
                    verify_fresh_eval_content(
                        eval_root / "main" / "model-input.jsonl",
                        eval_root / "main" / "hidden-answers.jsonl",
                        eval_root / "authorship" / "model-input.jsonl",
                        eval_root / "authorship" / "hidden-answers.jsonl",
                        scoring_path,
                        strict_sealed_shape=True,
                    )


class NoNomineeAnalyzerMutationTest(unittest.TestCase):
    def mutate_first_scored_item(self, artifacts: Path, edit) -> None:
        path = next(path for path in artifacts.rglob("scored-items.jsonl") if "smoke" not in path.parts)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        edit(rows[0])
        write_jsonl(path, rows)

    def test_fixed_sequence_order_is_exact(self):
        self.assertEqual(
            (
                "tail_displayed_exact3_minus_four_shot_displayed_exact3",
                "tail_first_raw_minus_four_shot_oracle128",
                "tail_displayed_exact3_minus_regex_four_shot_displayed_exact3",
                "tail_first_raw_minus_regex_four_shot_oracle128",
            ),
            tuple(row["contrast"] for row in FRESH_FIXED_SEQUENCE),
        )

    def test_tail_only_analysis_records_no_nominee_and_reports_four_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            output = analyze_with_exposure(artifacts, fresh, root / "analysis.json")
            self.assertIsNone(output["nominee"])
            self.assertEqual("not_applicable", output["promotion_endpoint"])
            steps = output["replication"]["fixed_sequence"]["steps"]
            self.assertEqual([row["contrast"] for row in FRESH_FIXED_SEQUENCE], [row["contrast"] for row in steps])
            self.assertEqual(["not_applicable", "failed", "failed", "failed"], [row["prior_step_status"] for row in steps])
            self.assertTrue(all(row["unit"] == "percentage points" for row in steps))
            self.assertIn("singleton_rows", output["replication"]["subsets"])

    def test_malformed_score_and_truncated_draws_stop(self):
        for label, edit, pattern in (
            ("malformed-score", lambda row: row["scores"].update({"exact_words@3": "yes"}), "malformed exact_words@3"),
            ("truncated-draws", lambda row: row.update({"draws": row["draws"][:-1]}), "truncated or malformed draws"),
        ):
            with self.subTest(label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
                self.mutate_first_scored_item(artifacts, edit)
                with self.assertRaisesRegex(ValueError, pattern):
                    analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_extra_scored_system_or_seed_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            victim = next(
                path
                for path in artifacts.rglob("summary.json")
                if "smoke" not in path.parts and path.parent.name == "fresh-main"
            )
            extra_dir = victim.parents[1] / "extra-seed80"
            extra_panel = extra_dir / "fresh-main"
            extra_panel.mkdir(parents=True)
            rows = victim.with_name("scored-items.jsonl").read_bytes()
            (extra_panel / "scored-items.jsonl").write_bytes(rows)
            summary = json.loads(victim.read_text(encoding="utf-8"))
            summary["seed"] = 80
            (extra_panel / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "extra"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_extra_scored_system_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            victim = next(
                path
                for path in artifacts.rglob("summary.json")
                if "smoke" not in path.parts and path.parent.name == "fresh-main"
            )
            extra_panel = victim.parents[1] / "extra-plain-base" / "fresh-main"
            extra_panel.mkdir(parents=True)
            (extra_panel / "scored-items.jsonl").write_bytes(victim.with_name("scored-items.jsonl").read_bytes())
            summary = json.loads(victim.read_text(encoding="utf-8"))
            summary.pop("adapter", None)
            summary["model"] = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
            summary["prompt"] = {"variant": "plain"}
            summary["decode"] = {"mode": "filter"}
            (extra_panel / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "extra"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_candidate_pin_under_no_nominee_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            grid_path = artifacts / "grid-summary.json"
            grid = json.loads(grid_path.read_text(encoding="utf-8"))
            candidate = {
                "run_name": "unexpected",
                "path": "/mnt/halo/stage3-ce/unexpected/checkpoint-1024",
                "files": {
                    "adapter_config.json": {"sha256": "c" * 64},
                    "adapter_model.safetensors": {"sha256": "b" * 64},
                },
            }
            grid["adapter_pin"]["candidate"] = candidate
            grid_path.write_text(json.dumps(grid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "candidate adapter pin is not allowed"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_scored_against_recomputed_label_disagreement_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            victim = next(
                path
                for path in artifacts.rglob("scored-items.jsonl")
                if "smoke" not in path.parts and path.parent.name == "fresh-main"
            )
            rows = [json.loads(line) for line in victim.read_text(encoding="utf-8").splitlines() if line]
            for row in rows:
                if row["id"] == "generic-row":
                    row["wording"] = "new"
                    row["near_duplicate"] = False
            write_jsonl(victim, rows)
            with self.assertRaisesRegex(ValueError, "scored exposure label disagreement"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")


class ReportingOverlapTest(unittest.TestCase):
    def test_overlap_row_is_retained_labelled_counted_and_not_aborted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = "ordinary overlap wording"
            input_path = root / "input.jsonl"
            answers_path = root / "answers.jsonl"
            training_path = root / "training.jsonl"
            write_jsonl(
                input_path,
                [
                    {
                        "id": "overlap-row",
                        "messages": [
                            {"role": "user", "content": "Conversation so far: (none)\n\nLetters: o o w"},
                            {"role": "assistant", "content": target},
                        ],
                        "meta": {"letters": "o o w", "group": "overlap-row", "wording": "new"},
                    }
                ],
            )
            write_jsonl(answers_path, [{"id": "overlap-row", "answer": target}])
            write_jsonl(
                training_path,
                [{"id": "train", "messages": [{"role": "user", "content": "prompt"}, {"role": "assistant", "content": target}]}],
            )
            output_dir = root / "out"
            args = SimpleNamespace(
                input_file=input_path,
                input_sha256="",
                cache=None,
                split="fresh-main",
                answers=answers_path,
                answers_sha256="",
                output_dir=output_dir,
                endpoint="http://example.invalid",
                batch_size=1,
                workers=1,
                timeout=1.0,
                max_items=None,
                wording="",
                decode="filter",
                rank="freq",
                mix_weight=0.0,
                score_candidates=False,
                score_base=False,
                training_file=[training_path],
                training_recipe=None,
                data_version="v3",
                processed_manifest_sha256="",
                draws=2,
                temperature=1.0,
                top_k=None,
                top_p=1.0,
                min_p=0.0,
                server_logprobs_mode="raw_logprobs",
                prompt_variant="plain",
                repair_words=0,
                repair_sim="none",
                repair_max_steps=0,
                record_row_times=False,
                seed=42,
                model="adapter",
                base_model=None,
                server_command=None,
                fresh_overlap_policy="report",
            )
            item = {
                "id": "overlap-row",
                "draws": [target, target],
                "ranked": [{"text": target}],
                "wording": "repeated",
                "near_duplicate": False,
                "max_tokens": 20,
                "decode": {},
                "pool": {},
                "agreement": {},
            }
            with mock.patch.object(evaluation_run, "_generate_with_endpoint", return_value=[item]):
                summary = evaluation_run.run(args)
            disclosure = summary["training_labels"]["fresh_overlaps"]
            self.assertEqual(1, disclosure["count"])
            self.assertTrue(disclosure["retained"])
            self.assertEqual("overlap-row", disclosure["rows"][0]["id"])
            self.assertEqual("repeated", disclosure["rows"][0]["wording"])
            scored = json.loads((output_dir / "scored-items.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual("repeated", scored["wording"])

            args_abort = SimpleNamespace(**{**vars(args), "fresh_overlap_policy": "abort", "output_dir": root / "abort-out"})
            with (
                mock.patch.object(evaluation_run, "_generate_with_endpoint", return_value=[item]),
                self.assertRaisesRegex(ValueError, "contaminated"),
            ):
                evaluation_run.run(args_abort)


if __name__ == "__main__":
    unittest.main()
