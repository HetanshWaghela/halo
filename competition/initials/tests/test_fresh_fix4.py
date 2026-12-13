import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from competition.initials.scripts import modal_serve

GRID_PATH = Path("competition/initials/evaluation/grids/fresh-prospective-replication-authorship.grid.json")


class MemoryAttemptClaims:
    def __init__(self):
        self.values = {}
        self.put_calls = []

    def put(self, key, value, skip_if_exists=False):
        exists = key in self.values
        written = not (skip_if_exists and exists)
        if written:
            self.values[key] = dict(value)
        self.put_calls.append(
            {
                "key": key,
                "value": dict(value),
                "skip_if_exists": skip_if_exists,
                "written": written,
            }
        )
        return written


def resolve_grid_model(value):
    if value == "base":
        return {
            "kind": "base",
            "tag": "base",
            "served_model": modal_serve.BASE_MODEL,
            "adapter": None,
            "spec": value,
        }
    return {
        "kind": "adapter",
        "tag": "friday-instruction-tail-checkpoint-1024",
        "served_model": "friday-instruction-tail-checkpoint-1024",
        "adapter": Path(value),
        "spec": value,
    }


class Server:
    def __enter__(self):
        return "http://127.0.0.1:8123"

    def __exit__(self, *_args):
        return False


class FreshFix4GridHarness:
    def __init__(self, test_case):
        self.test_case = test_case
        self.temporary = tempfile.TemporaryDirectory()
        test_case.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.results = self.root / "results"
        self.grid_root = self.root / "grid"

    def run(self, run_name, claims, *, smoke_side_effect=None, run_side_effect=None):
        entries = modal_serve.load_grid(modal_serve.REPO_ROOT / GRID_PATH)

        def run_entries(*_args, **_kwargs):
            if run_side_effect is not None:
                raise run_side_effect

        smoke_mock = mock.Mock(side_effect=smoke_side_effect) if smoke_side_effect is not None else mock.Mock(
            return_value={"enabled": True}
        )
        with (
            mock.patch.object(modal_serve, "RESULTS_ROOT", self.results),
            mock.patch.object(modal_serve.os, "chdir"),
            mock.patch.object(modal_serve, "VOLUME_ROOT", self.root / "volume"),
            mock.patch.object(modal_serve, "resolve_model", side_effect=resolve_grid_model),
            mock.patch.object(modal_serve, "create_fresh_result_root", return_value=self.grid_root),
            mock.patch.object(modal_serve, "prepare_grid_data", return_value={"v3": self.root / "processed"}) as prepare_data,
            mock.patch.object(modal_serve, "grid_adapters", return_value=([], 64)),
            mock.patch.object(modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}),
            mock.patch.object(modal_serve, "verify_candidate_adapter_file", return_value=None),
            mock.patch.object(modal_serve, "vllm_server", return_value=Server()),
            mock.patch.object(modal_serve, "verify_fresh_postsmoke_preflight", return_value={"ok": True}) as preflight,
            mock.patch.object(
                modal_serve,
                "fresh_grid_training_selection",
                return_value={"files": [], "recipe": "synthetic", "recipe_known": True},
            ),
            mock.patch.object(modal_serve, "run_fresh_smoke_gate", new=smoke_mock),
            mock.patch.object(modal_serve, "run_grid_entries", side_effect=run_entries) as run_grid,
            mock.patch.object(modal_serve, "run_fresh_auxiliary_outputs", return_value={"enabled": False}),
            mock.patch.object(modal_serve, "panel_input") as panel_input,
            mock.patch.object(modal_serve, "billing_record"),
            mock.patch.object(modal_serve.volume, "commit"),
        ):
            document = modal_serve.evaluate_grid.local(
                entries,
                run_name,
                "commit",
                "digest",
                hard_cap_minutes=1.0,
                fresh_manifest={"sealed": True},
                no_nominee=True,
                fresh_seal_pin=True,
                attempt_claims=claims,
            )
        marker_path = self.results / "fresh-real-generation-attempt.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8")) if marker_path.is_file() else None
        return document, marker, {
            "prepare_data": prepare_data,
            "preflight": preflight,
            "panel_input": panel_input,
            "run_grid": run_grid,
            "smoke": smoke_mock,
        }


class ConditionalClaimTest(unittest.TestCase):
    def test_first_claim_is_conditional_and_strict_grid_proceeds_to_a_spent_terminal_receipt(self):
        claims = MemoryAttemptClaims()
        document, marker, mocks = FreshFix4GridHarness(self).run("first-real", claims)
        key = modal_serve.fresh_generation_attempt_claim_key(modal_serve.EXPECTED_FRESH_SEAL_SHA256)
        self.assertEqual(1, len(claims.put_calls))
        put = claims.put_calls[0]
        self.assertEqual(key, put["key"])
        self.assertTrue(put["skip_if_exists"])
        self.assertTrue(put["written"])
        self.assertEqual("first-real", put["value"]["run_name"])
        self.assertEqual("commit", put["value"]["commit"])
        self.assertEqual("digest", put["value"]["image_digest"])
        self.assertEqual(modal_serve.EXPECTED_FRESH_SEAL_SHA256, put["value"]["fresh_seal_sha256"])
        self.assertIn("T", put["value"]["utc_time"])
        self.assertEqual("ok", document["status"])
        self.assertTrue(document["attempt_spent"])
        self.assertTrue(mocks["preflight"].called)
        self.assertTrue(mocks["run_grid"].called)
        self.assertEqual("completed", marker["state"])
        self.assertTrue(marker["input_accessed"])
        self.assertTrue(marker["generation_started"])
        self.assertTrue(marker["attempt_spent"])

    def test_second_distinct_run_is_refused_before_input_access_or_generation(self):
        claims = MemoryAttemptClaims()
        modal_serve.claim_fresh_generation_attempt(
            "first-real",
            "c" * 40,
            "sha256:first",
            modal_serve.EXPECTED_FRESH_SEAL_SHA256,
            claim_store=claims,
        )
        harness = FreshFix4GridHarness(self)
        document, marker, mocks = harness.run("second-real", claims)
        self.assertEqual(2, len(claims.put_calls))
        self.assertFalse(claims.put_calls[1]["written"])
        self.assertEqual("second-real", claims.put_calls[1]["value"]["run_name"])
        self.assertEqual("first-real", claims.values[claims.put_calls[0]["key"]]["run_name"])
        self.assertEqual("failed", document["status"])
        self.assertEqual("fresh_generation_attempt_refused", document["failure"]["reason"])
        self.assertFalse(document["failure"]["fresh_input_opened"])
        self.assertFalse(document["failure"]["fresh_generation_started"])
        self.assertTrue(document["failure"]["attempt_spent"])
        self.assertTrue(document["attempt_spent"])
        self.assertIsNone(marker)
        mocks["prepare_data"].assert_not_called()
        mocks["preflight"].assert_not_called()
        mocks["panel_input"].assert_not_called()
        mocks["run_grid"].assert_not_called()
        receipt = json.loads((harness.grid_root / "grid-attempt-refused.json").read_text(encoding="utf-8"))
        self.assertEqual("fresh_generation_attempt_refused", receipt["reason"])
        self.assertTrue(receipt["attempt_spent"])

    def test_terminal_input_access_state_cannot_regress_to_false(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(modal_serve, "RESULTS_ROOT", root):
                modal_serve.acquire_fresh_generation_attempt("run", "c" * 40, "digest", "a" * 64)
                modal_serve.update_fresh_generation_attempt("run", "input_accessed", input_access="test")
                modal_serve.update_fresh_generation_attempt(
                    "run",
                    "failed",
                    failure_reason="synthetic_terminalization",
                    input_accessed=False,
                    generation_started=False,
                    attempt_spent=True,
                )
                marker = modal_serve.read_fresh_generation_attempt()
        self.assertEqual("failed", marker["state"])
        self.assertTrue(marker["input_accessed"])
        self.assertIn("input_accessed_utc_time", marker)
        self.assertTrue(marker["attempt_spent"])

    def test_smoke_failure_after_input_preflight_preserves_access_truth_and_spends_attempt(self):
        claims = MemoryAttemptClaims()
        harness = FreshFix4GridHarness(self)
        document, marker, mocks = harness.run(
            "smoke-failure-real",
            claims,
            smoke_side_effect=RuntimeError("synthetic smoke failure"),
        )
        self.assertEqual("failed", document["status"])
        self.assertEqual("fresh_smoke_failed", document["failure"]["reason"])
        self.assertTrue(document["failure"]["fresh_input_opened"])
        self.assertFalse(document["failure"]["fresh_generation_started"])
        self.assertTrue(document["failure"]["attempt_spent"])
        self.assertTrue(document["attempt_spent"])
        mocks["run_grid"].assert_not_called()
        self.assertEqual("failed", marker["state"])
        self.assertTrue(marker["input_accessed"])
        self.assertIn("input_accessed_utc_time", marker)
        self.assertFalse(marker["generation_started"])
        self.assertTrue(marker["attempt_spent"])
        receipt = json.loads((harness.grid_root / "grid-smoke-failed.json").read_text(encoding="utf-8"))
        self.assertTrue(receipt["fresh_input_opened"])
        self.assertTrue(receipt["attempt_spent"])


class RevisionGuardTest(unittest.TestCase):
    def test_required_fix_revision_is_the_last_reviewed_commit(self):
        self.assertEqual("e4206805d5dea7cfc62fdd308981f117919cc7e4", modal_serve.REQUIRED_FRESH_FIX_COMMIT)


class SmokeOnlyClaimExemptionTest(unittest.TestCase):
    def test_smoke_only_never_calls_the_conditional_claim(self):
        entries = modal_serve.load_grid(modal_serve.REPO_ROOT / GRID_PATH)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                mock.patch.object(modal_serve.os, "chdir"),
                mock.patch.object(modal_serve, "VOLUME_ROOT", root / "volume"),
                mock.patch.object(modal_serve, "resolve_model", side_effect=resolve_grid_model),
                mock.patch.object(modal_serve, "create_fresh_result_root", return_value=root / "run"),
                mock.patch.object(modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}),
                mock.patch.object(modal_serve, "verify_candidate_adapter_file", return_value=None),
                mock.patch.object(modal_serve, "grid_adapters", return_value=([], 64)),
                mock.patch.object(modal_serve, "vllm_server", return_value=Server()),
                mock.patch.object(
                    modal_serve,
                    "run_fresh_smoke_gate",
                    return_value={"enabled": True, "generation": [], "teacher_forced": []},
                ),
                mock.patch.object(modal_serve, "claim_fresh_generation_attempt") as claim,
                mock.patch.object(modal_serve, "fresh_generation_attempt_claim_store") as claim_store,
                mock.patch.object(modal_serve, "billing_record"),
                mock.patch.object(modal_serve.volume, "commit"),
            ):
                document = modal_serve.evaluate_fresh_smoke_only.local(
                    entries,
                    "smoke-only-no-claim",
                    "commit",
                    "digest",
                    hard_cap_minutes=1.0,
                    no_nominee=True,
                )
            self.assertEqual("ok", document["status"])
            claim.assert_not_called()
            claim_store.assert_not_called()
