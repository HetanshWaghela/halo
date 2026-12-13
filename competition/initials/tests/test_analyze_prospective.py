import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.evaluation.jsonl import sha256_file, write_jsonl
from competition.initials.evaluation.prospective import authorship_rows
from competition.initials.scripts.analyze_prospective import BASE_MODEL, SEEDS, analyze


def scored_item(row_id, letters, target, first_text=None):
    first = first_text or target
    return {
        "id": row_id,
        "group": row_id.split("-")[0],
        "letters": letters,
        "draws": [first, target],
        "ranked": [{"text": first}, {"text": target}],
    }


def write_run(root, system, seed, panel, rows, model, prompt_variant, decode, input_sha256, answers_sha256):
    tag = f"{system}-seed{seed}"
    out = root / tag / panel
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


def write_analysis_fixture(root: Path):
    fresh = root / "fresh-eval"
    (fresh / "main").mkdir(parents=True)
    (fresh / "authorship").mkdir(parents=True)
    write_jsonl(fresh / "main" / "model-input.jsonl", [{"id": "main-row", "messages": []}])
    write_jsonl(fresh / "main" / "hidden-answers.jsonl", [{"id": "main-row", "answer": "hello there"}])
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
    hashes = {}
    manifest = {}
    for panel, rows in (("main", 1), ("authorship", len(authorship))):
        input_sha256 = sha256_file(fresh / panel / "model-input.jsonl")
        answers_sha256 = sha256_file(fresh / panel / "hidden-answers.jsonl")
        hashes[f"fresh-{panel}"] = (input_sha256, answers_sha256)
        manifest[panel] = {
            "rows": rows,
            "model_input": {"sha256": input_sha256},
            "hidden_answers": {"sha256": answers_sha256},
        }
    (fresh / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    artifacts = root / "artifacts"
    for system in ("trained", "four-shot-base", "constrained-base"):
        model = "adapter" if system == "trained" else BASE_MODEL
        prompt = "plain" if system == "trained" else "instructed"
        decode = "regex" if system == "constrained-base" else "filter"
        for seed in SEEDS:
            write_run(
                artifacts,
                system,
                seed,
                "fresh-main",
                [scored_item("main-row", "h t", "hello there")],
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
    return artifacts, fresh


class AnalyzeProspectiveTest(unittest.TestCase):
    def test_analysis_smoke_covers_replication_and_authorship(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            output = analyze(artifacts, fresh, root / "analysis.json")
            self.assertEqual(1.0, output["replication"]["systems"]["trained"]["first_raw"]["rate"])
            self.assertEqual(1.0, output["authorship_generation"]["systems"]["trained"]["own_context_recovery_top1"]["rate"])
            self.assertTrue(output["manifest_hashes_match"])
            self.assertTrue((root / "analysis.json").is_file())

    def test_analysis_rejects_a_run_summary_hash_that_differs_from_the_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            summary_path = next(artifacts.rglob("summary.json"))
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
