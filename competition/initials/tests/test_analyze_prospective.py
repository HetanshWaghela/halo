import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.evaluation.jsonl import sha256_file, write_json, write_jsonl
from competition.initials.evaluation.prospective import authorship_rows
from competition.initials.scripts.analyze_prospective import BASE_MODEL, SEEDS, analyze

TRAINED_TAG = "friday-instruction-tail-checkpoint-1024"
CANDIDATE_TAG = "r10-stage3-ce-v1-checkpoint-1024"
FILTER_TAG_OPTIONS = "filter-draws128-temperature1-topp1-rank-seqlogprob"
REGEX_TAG_OPTIONS = "regex-draws128-temperature1-topp1-prompt-instructed"


def scored_item(row_id, letters, target, first_text=None, wording="new", near_duplicate=False):
    first = first_text or target
    return {
        "id": row_id,
        "group": row_id.split("-")[0],
        "letters": letters,
        "wording": wording,
        "near_duplicate": near_duplicate,
        "draws": [first, target],
        "ranked": [{"text": first}, {"text": target}],
    }


def output_tag(system, seed):
    if system == "tail":
        tag = f"{TRAINED_TAG}-{FILTER_TAG_OPTIONS}"
    elif system == "candidate":
        tag = f"{CANDIDATE_TAG}-{FILTER_TAG_OPTIONS}"
    elif system == "four-shot-base":
        tag = f"base-{FILTER_TAG_OPTIONS.replace('rank-', 'prompt-instructed-rank-')}"
    else:
        tag = f"base-{REGEX_TAG_OPTIONS}"
    if seed != 42:
        tag += f"-seed{seed}"
    return f"{tag}-data-v3"


def write_run(root, system, seed, panel, rows, model, prompt_variant, decode, input_sha256, answers_sha256):
    out = root / output_tag(system, seed) / panel
    out.mkdir(parents=True)
    write_jsonl(out / "scored-items.jsonl", rows)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "model": model,
                "seed": seed,
                "split": panel,
                "prompt": {"variant": prompt_variant},
                "decode": {"mode": decode},
                "input": {"sha256": input_sha256},
                "answers": {"sha256": answers_sha256},
            }
        ),
        encoding="utf-8",
    )


def teacher_score_row(target_score=-1.0, counterpart_score=-2.0):
    return {
        "id": "teacher-row",
        "pair": "p1",
        "side": "left",
        "condition": "own",
        "letters": "s w c g",
        "target": {"text": "surely we can go", "seqlogprob": target_score, "tokens": 4},
        "counterpart": {"text": "speak with care going", "seqlogprob": counterpart_score, "tokens": 4},
        "cost": {"scoring": {"requests": 2, "total_tokens": 8}},
    }


def write_teacher_output(root, system, model, prompt_variant, smoke=False, smoke_key=""):
    out = root / "smoke" / smoke_key / "teacher-forced" if smoke else root / "auxiliary" / "teacher-forced" / system
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "teacher-forced-scores.jsonl", [teacher_score_row()])
    write_json(
        out / "teacher-forced-summary.json",
        {
            "schema": 1,
            "kind": "fresh-authorship-teacher-forced-scores",
            "model": model,
            "prompt_variant": prompt_variant,
            "seed": 42,
            "rows": 1,
        },
    )


def write_smoke_outputs(root):
    smoke_systems = {
        "tail-filter-seqlogprob": (TRAINED_TAG, "plain", "filter"),
        "candidate-filter-seqlogprob": (CANDIDATE_TAG, "plain", "filter"),
        "base-filter-seqlogprob": (BASE_MODEL, "instructed", "filter"),
        "base-regex": (BASE_MODEL, "instructed", "regex"),
    }
    (root / "smoke").mkdir(parents=True, exist_ok=True)
    write_json(root / "smoke" / "fresh-smoke-gate.json", {"kind": "fresh-smoke-gate", "ok": True})
    for key, (model, prompt_variant, decode) in smoke_systems.items():
        output = root / "smoke" / key / "output"
        output.mkdir(parents=True, exist_ok=True)
        panel = f"smoke-{key}"
        write_jsonl(output / "scored-items.jsonl", [scored_item(f"{key}-row", "s w c g", "surely we can go")])
        write_json(
            output / "summary.json",
            {
                "model": model,
                "seed": 42,
                "split": panel,
                "prompt": {"variant": prompt_variant},
                "decode": {"mode": decode},
                "input": {"sha256": "0" * 64},
                "answers": {"sha256": "0" * 64},
            },
        )
    write_teacher_output(root, "tail", TRAINED_TAG, "plain", smoke=True, smoke_key="tail-filter-seqlogprob")
    write_teacher_output(root, "candidate", CANDIDATE_TAG, "plain", smoke=True, smoke_key="candidate-filter-seqlogprob")
    write_teacher_output(
        root, "four-shot-base", BASE_MODEL, "instructed", smoke=True, smoke_key="base-filter-seqlogprob"
    )


def write_analysis_fixture(root: Path):
    fresh = root / "fresh-eval"
    (fresh / "main").mkdir(parents=True)
    (fresh / "authorship").mkdir(parents=True)
    write_jsonl(fresh / "main" / "model-input.jsonl", [{"id": "main-row", "messages": []}, {"id": "generic-row", "messages": []}])
    write_jsonl(
        fresh / "main" / "hidden-answers.jsonl",
        [{"id": "main-row", "answer": "hello there"}, {"id": "generic-row", "answer": "hello there"}],
    )
    pair = {
        "pair": "p1",
        "letters": "s w c g",
        "left": {"id": "l", "sentence": "surely we can go", "history": [{"speaker": "A", "text": "left"}]},
        "right": {"id": "r", "sentence": "speak with care going", "history": [{"speaker": "A", "text": "right"}]},
    }
    authorship, scoring = authorship_rows([pair])
    write_jsonl(fresh / "authorship" / "model-input.jsonl", [{"id": row["id"], "messages": []} for row in authorship])
    write_jsonl(
        fresh / "authorship" / "hidden-answers.jsonl", [{"id": row["id"], "answer": row["sentence"]} for row in authorship]
    )
    write_jsonl(fresh / "authorship" / "scoring-input.jsonl", scoring)
    write_json(fresh / "memory-privacy-testset.json", {"schema": 1, "scenarios": []})
    hashes = {}
    manifest = {"schema": 1, "kind": "sealed-fresh-prospective-inputs"}
    for panel, rows in (("main", 2), ("authorship", len(authorship))):
        input_sha256 = sha256_file(fresh / panel / "model-input.jsonl")
        answers_sha256 = sha256_file(fresh / panel / "hidden-answers.jsonl")
        hashes[f"fresh-{panel}"] = (input_sha256, answers_sha256)
        manifest[panel] = {
            "rows": rows,
            "model_input": {"sha256": input_sha256},
            "hidden_answers": {"sha256": answers_sha256},
        }
    manifest["memory_privacy"] = {
        "path": "submission/fresh/eval/memory-privacy-testset.json",
        "sha256": sha256_file(fresh / "memory-privacy-testset.json"),
        "scenarios": 0,
    }
    write_json(fresh / "manifest.json", manifest)

    artifacts = root / "artifacts"
    for system in ("tail", "candidate", "four-shot-base", "constrained-base"):
        model = {"tail": TRAINED_TAG, "candidate": CANDIDATE_TAG}.get(system, BASE_MODEL)
        prompt = "plain" if system in {"tail", "candidate"} else "instructed"
        decode = "regex" if system == "constrained-base" else "filter"
        for seed in SEEDS:
            write_run(
                artifacts,
                system,
                seed,
                "fresh-main",
                [
                    scored_item(
                        "main-row",
                        "h t",
                        "hello there",
                        first_text="wrong words" if system == "candidate" else None,
                    ),
                    scored_item("generic-row", "h t", "hello there", first_text="wrong words", near_duplicate=True),
                ],
                model,
                prompt,
                decode,
                *hashes["fresh-main"],
            )
            items = []
            for spec in scoring:
                text = spec["target"]
                if spec["condition"] == "swapped":
                    text = spec["counterpart_target"]
                items.append(scored_item(spec["id"], spec["letters"], spec["target"], first_text=text))
            write_run(artifacts, system, seed, "fresh-authorship", items, model, prompt, decode, *hashes["fresh-authorship"])
    write_teacher_output(artifacts, "tail", TRAINED_TAG, "plain")
    write_teacher_output(artifacts, "candidate", CANDIDATE_TAG, "plain")
    write_teacher_output(artifacts, "four-shot-base", BASE_MODEL, "instructed")
    write_smoke_outputs(artifacts)
    return artifacts, fresh


class AnalyzeProspectiveTest(unittest.TestCase):
    def test_analysis_end_to_end_on_complete_downloaded_run_tree_ignores_smoke_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            output = analyze(artifacts, fresh, root / "analysis.json")
            self.assertEqual(
                {"tail", "candidate", "four-shot-base", "constrained-base"}, set(output["replication"]["systems"])
            )
            self.assertEqual(0.5, output["replication"]["systems"]["tail"]["first_raw"]["rate"])
            self.assertEqual(0.0, output["replication"]["systems"]["candidate"]["first_raw"]["rate"])
            candidate_tail = output["replication"]["comparisons"]["candidate_first_raw_minus_tail_first_raw"]
            self.assertAlmostEqual(-0.5, candidate_tail["point_difference"])
            self.assertIn("candidate_pool_valid_minus_tail_pool_valid", output["replication"]["comparisons"])
            strict_trained = output["replication"]["subsets"]["strict_unseen_wording"]["systems"]["tail"]
            self.assertEqual(1.0, strict_trained["metrics"]["first_raw"]["rate"])
            self.assertEqual({"42": 1, "17": 1, "73": 1}, strict_trained["items_by_seed"])
            self.assertEqual({"42": 1, "17": 1, "73": 1}, strict_trained["excluded_items_by_seed"])
            self.assertIn("all rows", output["replication"]["subsets"]["all_rows"]["label"])
            self.assertEqual(1.0, output["authorship_generation"]["systems"]["tail"]["own_context_recovery_top1"]["rate"])
            self.assertEqual(
                1.0, output["authorship_generation"]["systems"]["candidate"]["own_context_recovery_top1"]["rate"]
            )
            self.assertIn(
                "candidate_own_context_recovery_top1_minus_tail_own_context_recovery_top1",
                output["authorship_generation"]["comparisons"],
            )
            self.assertTrue(output["manifest_hashes_match"])
            self.assertTrue(output["auxiliary_completeness"]["complete"])
            self.assertEqual({"tail", "candidate", "four-shot-base"}, {row["system"] for row in output["authorship_teacher_forced"]})
            self.assertEqual(3, len(output["authorship_teacher_forced"]))
            self.assertTrue((root / "analysis.json").is_file())

    def test_analysis_rejects_a_run_summary_hash_that_differs_from_the_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            summary_path = next(path for path in artifacts.rglob("summary.json") if "smoke" not in path.parts)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["input"]["sha256"] = "0" * 64
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not match the eval manifest"):
                analyze(artifacts, fresh, root / "analysis.json")
            document = json.loads((root / "analysis.json").read_text(encoding="utf-8"))
            self.assertFalse(document["manifest_hashes_match"])
            self.assertTrue(document["manifest_hash_problems"])


if __name__ == "__main__":
    unittest.main()
