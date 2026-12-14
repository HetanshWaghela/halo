import json
import os
import stat
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from competition.initials.evaluation import prospective
from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from competition.initials.evaluation.prospective import (
    DEFAULT_FRESH_SEED,
    build_prospective_inputs,
    verify_canonical_prospective_inputs,
)
from competition.initials.scripts import modal_serve
from competition.initials.scripts.analyze_prospective import analyze
from competition.initials.tests.test_analyze_prospective import write_analysis_fixture, write_exposure_fixture

GRID_PATH = Path("competition/initials/evaluation/grids/fresh-prospective-replication-authorship.grid.json")


def write_synthetic_sealed_fresh_root(root: Path) -> dict:
    fresh = root / "submission" / "fresh"
    build = fresh / "build"
    build.mkdir(parents=True)
    raw = [
        {"id": f"single{index}", "history": [], "sentence": "we can go" if index % 4 else "we can giggle"}
        for index in range(100)
    ]
    diagnostic = []
    pairs = []
    for index in range(36):
        pair_id = f"pair{index}"
        ids = []
        for side, target in (("left", "we can go"), ("right", "we could go")):
            row_id = f"{pair_id}-{side}"
            row = {
                "id": row_id,
                "history": [{"speaker": "A", "text": f"synthetic turn {side}"}],
                "sentence": target,
                "pair": pair_id,
            }
            raw.append(row)
            diagnostic.append(row)
            ids.append(row_id)
        pairs.append({"pair": pair_id, "ids": ids})
    write_jsonl(build / "dialogs.jsonl", raw)
    write_jsonl(build / "context-diagnostic.jsonl", diagnostic)
    write_json(build / "context-pairs.json", {"pairs": pairs})
    write_json(build / "conversion-manifest.json", {})
    (fresh / "ENTRIES.txt").write_text("synthetic fixture only\n", encoding="utf-8")
    seal = {
        "schema": 1,
        "rows": 172,
        "context_pairs": 36,
        "context_rows": 72,
        "fresh_model_output_preexisting": False,
        "git_commit": "7" * 40,
    }
    for key, path in (
        ("entries", fresh / "ENTRIES.txt"),
        ("dialogs", build / "dialogs.jsonl"),
        ("context_diagnostic", build / "context-diagnostic.jsonl"),
        ("context_pairs_file", build / "context-pairs.json"),
        ("conversion_manifest", build / "conversion-manifest.json"),
    ):
        seal[key] = {"path": str(path.relative_to(root)), "sha256": sha256_file(path)}
    write_json(fresh / "SEAL.json", seal)
    manifest = build_prospective_inputs(root, DEFAULT_FRESH_SEED)
    return {"seal_sha256": sha256_file(fresh / "SEAL.json"), "manifest": manifest}


@contextmanager
def synthetic_pin_patches(pin: str):
    with (
        mock.patch.object(prospective, "EXPECTED_FRESH_SEAL_SHA256", pin),
        mock.patch.object(modal_serve, "EXPECTED_FRESH_SEAL_SHA256", pin),
        mock.patch.object(modal_serve, "verify_launch_checkout_contains_required_fix"),
        mock.patch.object(modal_serve, "verify_fresh_tree_tracked_clean"),
    ):
        yield


def eval_manifest(root: Path) -> dict:
    return json.loads((root / "submission" / "fresh" / "eval" / "manifest.json").read_text(encoding="utf-8"))


def update_main_manifest_hashes(root: Path) -> None:
    eval_root = root / "submission" / "fresh" / "eval"
    manifest_path = eval_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["main"]["model_input"]["sha256"] = sha256_file(eval_root / "main" / "model-input.jsonl")
    manifest["main"]["hidden_answers"]["sha256"] = sha256_file(eval_root / "main" / "hidden-answers.jsonl")
    write_json(manifest_path, manifest)


class CanonicalFreshRebindingTest(unittest.TestCase):
    def make_root(self, temporary: str) -> tuple[Path, str]:
        root = Path(temporary)
        built = write_synthetic_sealed_fresh_root(root)
        return root, built["seal_sha256"]

    def assert_local_and_remote_reject(self, root: Path, pin: str, pattern: str) -> None:
        with synthetic_pin_patches(pin):
            with self.assertRaisesRegex(ValueError, pattern):
                modal_serve.verify_fresh_launch_preconditions(root, fresh_seal_sha256=pin)
            with (
                mock.patch.object(modal_serve, "workspace_root", return_value=root),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                modal_serve.verify_fresh_postsmoke_preflight(eval_manifest(root), root, strict_sealed_shape=True)

    def test_canonical_rebinding_passes_local_staging_and_remote_preflight(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, pin = self.make_root(temporary)
            direct = verify_canonical_prospective_inputs(root)
            self.assertEqual(172, direct["row_groups"]["main_rows"])
            self.assertEqual(288, direct["row_groups"]["authorship_rows"])
            self.assertEqual({"fresh-main": 172, "fresh-authorship": 288}, direct["loader_rows"])
            self.assertGreater(direct["compiled_regexes"], 0)
            self.assertEqual(64, len(direct["manifest_sha256"]))
            with synthetic_pin_patches(pin):
                local = modal_serve.verify_fresh_launch_preconditions(root, fresh_seal_sha256=pin)
                self.assertEqual(pin, local["seal"]["sha256"])
                with (
                    mock.patch.object(modal_serve, "workspace_root", return_value=root),
                    mock.patch.object(
                        modal_serve, "pinned_fresh_training_file_selection", return_value={"verified": []}
                    ),
                ):
                    remote = modal_serve.verify_fresh_postsmoke_preflight(
                        eval_manifest(root), root, strict_sealed_shape=True
                    )
            self.assertEqual(direct["manifest_sha256"], remote["canonical_rebinding"]["manifest_sha256"])
            self.assertEqual(direct["derived_sha256"], remote["canonical_rebinding"]["derived_sha256"])

    def test_altered_answer_with_refreshed_manifest_digest_fails_before_spend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, pin = self.make_root(temporary)
            answers_path = root / "submission" / "fresh" / "eval" / "main" / "hidden-answers.jsonl"
            rows = read_jsonl(answers_path)
            rows[0]["answer"] = "synthetic altered answer"
            rows[0]["answer_sha256"] = sha256_text(rows[0]["answer"])
            write_jsonl(answers_path, rows)
            update_main_manifest_hashes(root)
            with self.assertRaisesRegex(ValueError, "canonical sealed-input reconstruction"):
                verify_canonical_prospective_inputs(root)
            self.assert_local_and_remote_reject(root, pin, "canonical sealed-input reconstruction")

    def test_different_shuffle_seed_fails_before_spend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, pin = self.make_root(temporary)
            build_prospective_inputs(root, seed=7)
            with self.assertRaisesRegex(ValueError, "canonical sealed-input reconstruction"):
                verify_canonical_prospective_inputs(root)
            self.assert_local_and_remote_reject(root, pin, "canonical sealed-input reconstruction")

    def test_duplicate_singleton_id_fails_before_spend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, pin = self.make_root(temporary)
            eval_root = root / "submission" / "fresh" / "eval"
            input_path = eval_root / "main" / "model-input.jsonl"
            answers_path = eval_root / "main" / "hidden-answers.jsonl"
            input_rows = read_jsonl(input_path)
            answer_rows = read_jsonl(answers_path)
            singleton_positions = [
                index for index, row in enumerate(input_rows) if not str(row.get("meta", {}).get("pair") or "")
            ]
            first, second = singleton_positions[:2]
            duplicate_id = str(input_rows[first]["id"])
            input_rows[second]["id"] = duplicate_id
            answer_rows[second]["id"] = duplicate_id
            write_jsonl(input_path, input_rows)
            write_jsonl(answers_path, answer_rows)
            update_main_manifest_hashes(root)
            with self.assertRaisesRegex(ValueError, "duplicate IDs"):
                verify_canonical_prospective_inputs(root)
            self.assert_local_and_remote_reject(root, pin, "duplicate IDs")


class NoEmptyPinBypassTest(unittest.TestCase):
    def test_candidate_free_fresh_grid_requires_reporting_mode_and_pin(self):
        with mock.patch.object(modal_serve, "verify_fresh_launch_preconditions") as verify:
            with self.assertRaisesRegex(ValueError, "explicit --no-nominee reporting mode"):
                modal_serve.prepare_grid_launch(GRID_PATH, modal_serve.REPO_ROOT)
            verify.assert_not_called()
            with self.assertRaisesRegex(ValueError, "--fresh-seal-sha256 is required"):
                modal_serve.prepare_grid_launch(GRID_PATH, modal_serve.REPO_ROOT, no_nominee=True)
            verify.assert_not_called()

    def test_direct_no_nominee_analysis_calls_the_pin_verifier_even_when_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            files = write_exposure_fixture(root, include_stage3=False)
            base_hashes = {stage: sha256_file(files[stage]) for stage in ("parent", "replay", "tail")}
            for pin in ("", "0" * 64):
                with self.subTest(pin=pin or "empty"), self.assertRaisesRegex(
                    ValueError, "--fresh-seal-sha256 does not match"
                ):
                    analyze(
                        artifacts,
                        fresh,
                        root / "analysis.json",
                        exposure_files=files,
                        base_exposure_sha256=base_hashes,
                        fresh_seal_sha256=pin,
                    )

    def test_synthetic_smoke_mode_remains_exempt_from_real_input_pinning(self):
        source = Path(modal_serve.__file__).read_text(encoding="utf-8")
        smoke_body = source.split('if mode == "smoke-only":', 1)[1].split('if mode == "frozen-public":', 1)[0]
        self.assertNotIn("prepare_grid_launch", smoke_body)
        self.assertNotIn("fresh_seal_sha256", smoke_body)
        self.assertNotIn("acquire_fresh_generation_attempt", smoke_body)


class AttemptStateTest(unittest.TestCase):
    def test_input_start_and_terminal_states_are_recorded_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(modal_serve, "RESULTS_ROOT", root):
                modal_serve.acquire_fresh_generation_attempt("run", "c" * 40, "digest", "a" * 64)
                modal_serve.update_fresh_generation_attempt("run", "input_accessed", input_access="test")
                marker = modal_serve.read_fresh_generation_attempt()
                self.assertTrue(marker["input_accessed"])
                self.assertFalse(marker["generation_started"])
                self.assertIn("acquired_utc_time", marker)
                self.assertIn("input_accessed_utc_time", marker)
                self.assertNotIn("started_utc_time", marker)
                modal_serve.update_fresh_generation_attempt("run", "started")
                marker = modal_serve.read_fresh_generation_attempt()
                self.assertTrue(marker["generation_started"])
                self.assertIn("started_utc_time", marker)
                modal_serve.update_fresh_generation_attempt("run", "completed", terminal_status="ok")
                marker = modal_serve.read_fresh_generation_attempt()
                self.assertEqual("completed", marker["state"])
                with self.assertRaisesRegex(modal_serve.FreshGenerationAttemptRefused, "terminal"):
                    modal_serve.update_fresh_generation_attempt("run", "started")
                with self.assertRaisesRegex(modal_serve.FreshGenerationAttemptRefused, "refusing another"):
                    modal_serve.acquire_fresh_generation_attempt("next", "d" * 40, "digest", "a" * 64)

    def run_grid_with_attempt(self, run_side_effect):
        entries = modal_serve.load_grid(modal_serve.REPO_ROOT / GRID_PATH)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        results = root / "results"
        grid_root = root / "grid"
        observed = {}

        class Server:
            def __enter__(self):
                return "http://127.0.0.1:8123"

            def __exit__(self, *_args):
                return False

        def resolve(value):
            if value == "base":
                return {"kind": "base", "tag": "base", "served_model": modal_serve.BASE_MODEL, "adapter": None, "spec": value}
            return {
                "kind": "adapter",
                "tag": "tail",
                "served_model": "tail",
                "adapter": Path(value),
                "spec": value,
            }

        def run_entries(*args, **kwargs):
            observed["state_at_first_draw"] = modal_serve.read_fresh_generation_attempt()["state"]
            observed["commit_calls_at_first_draw"] = modal_serve.volume.commit.call_count
            if run_side_effect is not None:
                raise run_side_effect

        with (
            mock.patch.object(modal_serve, "RESULTS_ROOT", results),
            mock.patch.object(modal_serve.os, "chdir"),
            mock.patch.object(modal_serve, "VOLUME_ROOT", root / "volume"),
            mock.patch.object(modal_serve, "resolve_model", side_effect=resolve),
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
            mock.patch.object(modal_serve, "run_grid_entries", side_effect=run_entries),
            mock.patch.object(modal_serve, "run_fresh_auxiliary_outputs", return_value={"enabled": False}),
            mock.patch.object(modal_serve, "billing_record"),
            mock.patch.object(modal_serve.volume, "commit"),
        ):
            document = modal_serve.evaluate_grid.local(
                entries,
                "attempt-run",
                "commit",
                "digest",
                hard_cap_minutes=1.0,
                fresh_manifest={"sealed": True},
                no_nominee=True,
                fresh_seal_pin=True,
                attempt_claims=mock.Mock(),
            )
        marker = json.loads((results / "fresh-real-generation-attempt.json").read_text(encoding="utf-8"))
        return document, marker, observed

    def test_started_is_committed_before_the_first_real_draw_and_completed_at_end(self):
        document, marker, observed = self.run_grid_with_attempt(None)
        self.assertEqual("ok", document["status"])
        self.assertEqual("started", observed["state_at_first_draw"])
        self.assertGreaterEqual(observed["commit_calls_at_first_draw"], 3)
        self.assertEqual("completed", marker["state"])
        self.assertTrue(marker["input_accessed"])
        self.assertTrue(marker["generation_started"])
        self.assertIn("input_accessed_utc_time", marker)
        self.assertIn("started_utc_time", marker)
        self.assertIn("completed_utc_time", marker)

    def test_timeout_after_start_is_terminal_failed_never_not_started(self):
        document, marker, observed = self.run_grid_with_attempt(
            modal_serve.EvaluationDeadlineExceeded("synthetic cap")
        )
        self.assertEqual("stopped", document["status"])
        self.assertEqual("started", observed["state_at_first_draw"])
        self.assertEqual("failed", marker["state"])
        self.assertTrue(marker["generation_started"])
        self.assertEqual("hard_time_cap", marker["stopped_reason"])


class ArtifactRetrievalCommandTest(unittest.TestCase):
    def test_parent_directory_download_shape_creates_run_directory_locally(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_name = "synthetic-run"
            remote = root / "remote" / run_name
            remote.mkdir(parents=True)
            (remote / "grid-summary.json").write_text('{"status":"ok"}\n', encoding="utf-8")
            parent = root / "artifacts"
            parent.mkdir()
            fake_bin = root / "bin"
            fake_bin.mkdir()
            modal = fake_bin / "modal"
            modal.write_text(
                "#!/bin/sh\nset -eu\ntest \"$1\" = volume\ntest \"$2\" = get\ntest \"$3\" = --force\n"
                f"cp -R {json.dumps(str(remote.parent))}/$(basename \"$5\") \"$6\"\n",
                encoding="utf-8",
            )
            modal.chmod(modal.stat().st_mode | stat.S_IXUSR)
            script = f"""
set -eu
RUN_NAME={run_name}
PARENT={parent}
ART="$PARENT/$RUN_NAME"
mkdir -p "$PARENT"
test ! -e "$ART"
modal volume get --force initials-halo-runs "/results/${{RUN_NAME}}" "$PARENT"
test -s "$ART/grid-summary.json"
"""
            environment = dict(os.environ)
            environment["PATH"] = f"{fake_bin}:{environment.get('PATH', '')}"
            result = subprocess.run(["/bin/sh", "-c", script], env=environment, capture_output=True, text=True, check=False)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertTrue((parent / run_name / "grid-summary.json").is_file())
            self.assertFalse((parent / run_name).is_file() and (parent / run_name).is_symlink())


if __name__ == "__main__":
    unittest.main()
