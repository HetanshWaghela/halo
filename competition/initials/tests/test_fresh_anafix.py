import json
import shutil
import tempfile
import unittest
from pathlib import Path

from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from competition.initials.evaluation.rerank import pool_for_item
from competition.initials.evaluation.scoring import score_item
from competition.initials.tests.test_analyze_prospective import analyze_with_exposure, write_analysis_fixture


class FreshAnalyzerEvidenceCounterexampleTest(unittest.TestCase):
    def fixture(self, root):
        return write_analysis_fixture(root, include_candidate=False)

    def assert_rejected(self, artifacts, fresh, root, pattern):
        output = root / "analysis.json"
        with self.assertRaisesRegex(ValueError, pattern):
            analyze_with_exposure(artifacts, fresh, output)
        self.assertFalse(output.exists())

    def panel_file(self, artifacts, filename="scored-items.jsonl", panel="fresh-main", model_part="friday"):
        return next(
            path
            for path in artifacts.rglob(filename)
            if "smoke" not in path.parts and path.parent.name == panel and model_part in str(path)
        )

    def non_smoke_summaries(self, artifacts):
        return [path for path in artifacts.rglob("summary.json") if "smoke" not in path.parts]

    def rewrite_scored_and_raw(self, scored_path, transform):
        rows = read_jsonl(scored_path)
        for row in rows:
            transform(row)
        write_jsonl(scored_path, rows)
        raw_path = scored_path.with_name("per-item.jsonl")
        raw_rows = read_jsonl(raw_path)
        for row in raw_rows:
            transform(row)
        write_jsonl(raw_path, raw_rows)
        summary_path = scored_path.with_name("summary.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["artifacts"]["scored_items_sha256"] = sha256_file(scored_path)
        summary["artifacts"]["per_item_sha256"] = sha256_file(raw_path)
        write_json(summary_path, summary)

    def test_swapped_decoder_labels_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = self.fixture(root)
            for path in self.non_smoke_summaries(artifacts):
                summary = json.loads(path.read_text(encoding="utf-8"))
                if summary.get("model") != "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16":
                    continue
                mode = summary["decode"]["mode"]
                summary["decode"]["mode"] = "regex" if mode == "filter" else "filter"
                path.write_text(json.dumps(summary), encoding="utf-8")
            self.assert_rejected(artifacts, fresh, root, "declared prompt, decode and rank|reviewed grid configuration|exact reviewed-grid result tag")

    def test_replaced_raw_draws_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = self.fixture(root)
            path = self.panel_file(artifacts)

            def replace_draws(row):
                row["draws"] = ["wrong word"] * 128
                row["decode"]["letter_mismatches"] = 128
                row["decode"]["filter_fallback"] = True
                row["decode"].pop("display_suppressed_candidates", None)

            self.rewrite_scored_and_raw(path, replace_draws)
            self.assert_rejected(artifacts, fresh, root, "raw letter-validity|displayed ranks|stored exact-match|non-draw candidate")

    def test_emptied_displayed_ranks_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = self.fixture(root)
            path = self.panel_file(artifacts)
            rows = read_jsonl(path)
            rows[0]["ranked"] = []
            rows[0]["scores"] = score_item("hello there", [])
            rows[0]["pool"] = pool_for_item(rows[0]["candidates"], "hello there", rows[0]["draws"], [])
            rows[0]["target_index"] = rows[0]["pool"]["target_index"]
            write_jsonl(path, rows)
            raw_path = path.with_name("per-item.jsonl")
            raw_rows = read_jsonl(raw_path)
            raw_rows[0]["ranked"] = []
            raw_rows[0]["pool"] = pool_for_item(raw_rows[0]["candidates"], "hello there", raw_rows[0]["draws"], [])
            raw_rows[0]["target_index"] = raw_rows[0]["pool"]["target_index"]
            write_jsonl(raw_path, raw_rows)
            summary_path = path.with_name("summary.json")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["artifacts"]["scored_items_sha256"] = sha256_file(path)
            summary["artifacts"]["per_item_sha256"] = sha256_file(raw_path)
            write_json(summary_path, summary)
            self.assert_rejected(artifacts, fresh, root, "displayed ranks do not recompute")

    def test_stripped_pair_labels_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = self.fixture(root)
            path = self.panel_file(artifacts, panel="fresh-authorship")
            self.rewrite_scored_and_raw(path, lambda row: row.pop("pair", None))
            self.assert_rejected(artifacts, fresh, root, "pair")

    def test_duplicated_teacher_row_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = self.fixture(root)
            scores_path = artifacts / "auxiliary" / "teacher-forced" / "tail" / "teacher-forced-scores.jsonl"
            rows = read_jsonl(scores_path)
            rows[-1] = dict(rows[3])
            write_jsonl(scores_path, rows)
            summary_path = scores_path.with_name("teacher-forced-summary.json")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["scores"]["sha256"] = sha256_file(scores_path)
            write_json(summary_path, summary)
            self.assert_rejected(artifacts, fresh, root, "teacher-forced")

    def test_failed_grid_fields_kept_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = self.fixture(root)
            path = artifacts / "grid-summary.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            document.update(
                {
                    "exit_code": 1,
                    "failed_entries": [{"error": "synthetic failure"}],
                    "failure": {"kind": "timeout"},
                    "stopped": {"reason": "deadline"},
                }
            )
            write_json(path, document)
            self.assert_rejected(artifacts, fresh, root, "incomplete or failed|exit code")

    def test_missing_exposure_value_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = self.fixture(root)
            path = self.panel_file(artifacts)
            def strip_exposure(row):
                if row["id"] == "main-row":
                    row.pop("near_duplicate", None)

            self.rewrite_scored_and_raw(path, strip_exposure)
            self.assert_rejected(artifacts, fresh, root, "actual boolean near_duplicate")


class FreshAnalyzerArtifactReconciliationTest(unittest.TestCase):
    def test_orphan_panel_file_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            source = next(
                path for path in artifacts.rglob("scored-items.jsonl") if "smoke" not in path.parts
            )
            orphan_dir = artifacts / "orphan-tag" / "fresh-main"
            orphan_dir.mkdir(parents=True)
            shutil.copy2(source, orphan_dir / "scored-items.jsonl")
            output = root / "analysis.json"
            with self.assertRaisesRegex(ValueError, "extra or orphan"):
                analyze_with_exposure(artifacts, fresh, output)
            self.assertFalse(output.exists())

    def test_third_teacher_receipt_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            source = artifacts / "auxiliary" / "teacher-forced" / "tail"
            shutil.copytree(source, artifacts / "auxiliary" / "teacher-forced-copy" / "tail")
            output = root / "analysis.json"
            with self.assertRaisesRegex(ValueError, "duplicate teacher-forced|not exactly one seed-42"):
                analyze_with_exposure(artifacts, fresh, output)
            self.assertFalse(output.exists())

    def test_scored_file_digest_tampering_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            path = next(
                path for path in artifacts.rglob("scored-items.jsonl") if "smoke" not in path.parts
            )
            rows = read_jsonl(path)
            path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
            output = root / "analysis.json"
            with self.assertRaisesRegex(ValueError, "scored_items_sha256|displayed ranks|raw evidence"):
                analyze_with_exposure(artifacts, fresh, output)
            self.assertFalse(output.exists())

    def test_missing_successful_smoke_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            (artifacts / "smoke" / "fresh-smoke-gate.json").unlink()
            output = root / "analysis.json"
            with self.assertRaisesRegex(ValueError, "successful fresh smoke receipt"):
                analyze_with_exposure(artifacts, fresh, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
