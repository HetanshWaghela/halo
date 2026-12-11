import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from competition.initials.evaluation.jsonl import write_jsonl
from competition.initials.evaluation.run import BASE_MODEL_NAME, load_rows
from competition.initials.evaluation.scoring import score_item
from competition.initials.scripts.compare_frozen_rows import (
    PANEL_ORDER,
    REPEAT_SEEDS,
    TAIL_MODEL,
    build_comparison,
    frozen_panel_contract,
    main,
)


def summary(panel: str, seed: int, variant: str, model: str, hits: int, sha256: str | None = None) -> dict:
    contract = frozen_panel_contract()[panel]
    items = contract["eval_rows"]
    section = {"exact_words@3": {"hits": hits, "rate": hits / items}, "items": items}

    def empty_section(count: int) -> dict:
        return {"exact_words@3": {"hits": 0, "rate": 0.0}, "items": count}

    return {
        "schema": 1,
        "split": panel,
        "model": model,
        "seed": seed,
        "input": {"path": str(contract["path"]), "sha256": sha256 or contract["sha256"], "rows": items},
        "selection": {"wording": "all", "max_items": contract["max_items"]},
        "sampler": {"draws": 128, "temperature": 1.0, "top_p": 1.0, "min_p": 0.0, "seed": seed},
        "prompt": {"variant": variant},
        "decode": {"mode": "filter", "draws": 128 * items, "letter_mismatches": 0, "filter_fallbacks": 0},
        "rank": {"mode": "seqlogprob", "mix_weight": 1.0, "score_base": False, "score_candidates": False},
        "data": {"version": "v3"},
        "scores": {
            "all": section,
            "strict": empty_section(contract["strict_rows"]),
            "by_wording": {
                wording: empty_section(count) for wording, count in contract["wording_counts"].items() if count
            },
        },
    }


def write_rows(root: Path, model: str, variants: tuple[str, ...], offset: int) -> None:
    for variant in variants:
        for seed in REPEAT_SEEDS:
            for panel_index, panel in enumerate(PANEL_ORDER):
                items = frozen_panel_contract()[panel]["eval_rows"]
                hits = min(items, offset + seed + panel_index)
                path = root / variant / f"seed-{seed}" / panel / "summary.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(summary(panel, seed, variant, model, hits)), encoding="utf-8")


class CompareFrozenRowsTest(unittest.TestCase):
    def test_build_comparison_validates_and_writes_tail_against_base_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tail_root = root / "tail"
            base_root = root / "base"
            write_rows(tail_root, TAIL_MODEL, ("plain",), 100)
            write_rows(base_root, BASE_MODEL_NAME, ("plain", "instructed"), 40)
            document = build_comparison(tail_root, base_root)
            self.assertEqual("frozen-tail-against-base-comparison", document["kind"])
            self.assertIn("ALL-EQUAL-WEIGHT", document["markdown"])
            self.assertIn("tail minus plain", document["markdown"])
            self.assertEqual(6, len(document["tables"]["panel_rows"]))
            self.assertEqual(3, len(document["tables"]["seed_rows"]))
            means = document["tables"]["means"]["all_equal_weight"]
            self.assertGreater(means["tail_rate"], means["plain_base_rate"])
            self.assertEqual(0, document["validation"]["tail_visible_score_recheck"]["rows_recomputed"])
            self.assertEqual(18, document["validation"]["tail_visible_score_recheck"]["panels_without_scored_items"])
            self.assertEqual(36, document["validation"]["base_visible_score_recheck"]["panels_without_scored_items"])
            self.assertIn("18 panels had no scored-items.jsonl", document["markdown"])
            self.assertIn("36 panels had no scored-items.jsonl", document["markdown"])

    def test_cli_writes_markdown_and_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tail_root = root / "tail"
            base_root = root / "base"
            output = root / "out"
            write_rows(tail_root, TAIL_MODEL, ("plain",), 100)
            write_rows(base_root, BASE_MODEL_NAME, ("plain", "instructed"), 40)
            argv = [
                "compare_frozen_rows.py",
                "--tail-root",
                str(tail_root),
                "--base-root",
                str(base_root),
                "--output-dir",
                str(output),
            ]
            with mock.patch.object(sys, "argv", argv):
                main()
            markdown = (output / "frozen-comparison.md").read_text(encoding="utf-8")
            document = json.loads((output / "frozen-comparison.json").read_text(encoding="utf-8"))
            self.assertIn("ALL-EQUAL-WEIGHT", markdown)
            self.assertEqual(markdown, document["markdown"])

    def test_row_level_recheck_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tail_root = root / "tail"
            base_root = root / "base"
            write_rows(tail_root, TAIL_MODEL, ("plain",), 100)
            write_rows(base_root, BASE_MODEL_NAME, ("plain", "instructed"), 40)
            contract = frozen_panel_contract()["dev"]
            input_row = load_rows(contract["path"])[0]
            ranked = [{"text": input_row["target"]}]
            wrong_scores = dict(score_item(input_row["target"], ranked))
            wrong_scores["exact_words@1"] = not wrong_scores["exact_words@1"]
            summary_path = tail_root / "plain" / "seed-42" / "dev" / "summary.json"
            write_jsonl(
                summary_path.parent / "scored-items.jsonl",
                [
                    {
                        "id": input_row["id"],
                        "letters": input_row["letters"],
                        "decode": {"mode": "filter"},
                        "ranked": ranked,
                        "scores": wrong_scores,
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "row-level visible score recheck"):
                build_comparison(tail_root, base_root)

    def test_wrong_input_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tail_root = root / "tail"
            base_root = root / "base"
            write_rows(tail_root, TAIL_MODEL, ("plain",), 100)
            write_rows(base_root, BASE_MODEL_NAME, ("plain", "instructed"), 40)
            bad = tail_root / "plain" / "seed-42" / "dev" / "summary.json"
            bad.write_text(json.dumps(summary("dev", 42, "plain", TAIL_MODEL, 100, sha256="0" * 64)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "input hash"):
                build_comparison(tail_root, base_root)

    def test_missing_fewshot_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tail_root = root / "tail"
            base_root = root / "base"
            write_rows(tail_root, TAIL_MODEL, ("plain",), 100)
            write_rows(base_root, BASE_MODEL_NAME, ("plain",), 40)
            with self.assertRaisesRegex(ValueError, "missing"):
                build_comparison(tail_root, base_root)


if __name__ == "__main__":
    unittest.main()
