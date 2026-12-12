import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.evaluation.jsonl import write_jsonl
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


def write_run(root, system, seed, panel, rows, model, prompt_variant, decode):
    tag = f"{system}-seed{seed}"
    out = root / tag / panel
    out.mkdir(parents=True)
    write_jsonl(out / "scored-items.jsonl", rows)
    (out / "summary.json").write_text(
        json.dumps({"model": model, "seed": seed, "split": panel, "prompt": {"variant": prompt_variant}, "decode": {"mode": decode}}),
        encoding="utf-8",
    )


class AnalyzeProspectiveTest(unittest.TestCase):
    def test_analysis_smoke_covers_replication_and_authorship(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fresh = root / "fresh-eval"
            (fresh / "main").mkdir(parents=True)
            (fresh / "authorship").mkdir(parents=True)
            write_jsonl(fresh / "main" / "hidden-answers.jsonl", [{"id": "main-row", "answer": "hello there"}])
            pair = {
                "pair": "p1",
                "letters": "s w c g",
                "left": {"id": "l", "sentence": "surely we can go", "history": [{"speaker": "A", "text": "left"}]},
                "right": {"id": "r", "sentence": "speak with care going", "history": [{"speaker": "A", "text": "right"}]},
            }
            authorship, scoring = authorship_rows([pair])
            write_jsonl(fresh / "authorship" / "hidden-answers.jsonl", [{"id": row["id"], "answer": row["sentence"]} for row in authorship])
            write_jsonl(fresh / "authorship" / "scoring-input.jsonl", scoring)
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
                    )
                    items = []
                    for spec in scoring:
                        text = spec["target"]
                        if spec["condition"] == "swapped":
                            text = spec["counterpart_target"]
                        items.append(scored_item(spec["id"], spec["letters"], spec["target"], first_text=text))
                    write_run(artifacts, system, seed, "fresh-authorship", items, model, prompt, decode)
            output = analyze(artifacts, fresh, root / "analysis.json")
            self.assertEqual(1.0, output["replication"]["systems"]["trained"]["first_raw"]["rate"])
            self.assertEqual(1.0, output["authorship_generation"]["systems"]["trained"]["own_context_recovery_top1"]["rate"])
            self.assertTrue((root / "analysis.json").is_file())


if __name__ == "__main__":
    unittest.main()
