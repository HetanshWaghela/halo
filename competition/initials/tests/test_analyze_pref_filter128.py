import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.evaluation.jsonl import write_json, write_jsonl
from competition.initials.scripts.analyze_pref_filter128 import analyze, miss_bucket
from competition.initials.scripts.decide_tail import VALIDATION_PANELS


def candidate(text, count=1, seqlogprob=-1.0):
    return {"text": text, "count": count, "seqlogprob": seqlogprob, "tokens": len(text.split())}


def scored_row(row_id, target, hit, target_rank=-1, count=2):
    ranked = [candidate(f"rival {index}") for index in range(4)]
    candidates = [candidate(f"rival {index}") for index in range(4)]
    if target_rank >= 0:
        ranked.insert(target_rank, candidate(target, count=count, seqlogprob=-0.7))
        candidates.insert(target_rank, candidate(target, count=count, seqlogprob=-0.7))
    return {
        "id": row_id,
        "group": row_id.rsplit("-", 1)[0],
        "target": target,
        "prompt_sha256": "prompt-" + row_id,
        "target_sha256": "target-" + row_id,
        "rank": {"mode": "seqlogprob"},
        "scores": {"exact_words@3": hit},
        "ranked": ranked,
        "candidates": candidates,
        "pool": {
            "target_in_pool": target_rank >= 0,
            "target_in_top3": 0 <= target_rank < 3,
            "target_index": target_rank,
            "samples": 128,
        },
    }


def write_entry(root, decode, rows_by_panel):
    root.mkdir(parents=True)
    write_json(
        root / "evaluation-summary.json",
        {
            "decode": decode,
            "draws": 128 if decode == "filter" else 32,
            "rank": "seqlogprob",
            "commit": "test-commit",
            "display_rule": "letter-valid-visible-v1" if decode == "filter" else "all-ranked-visible-v0",
            "panels": {panel: {"input": {"rows": len(rows)}} for panel, rows in rows_by_panel.items()},
        },
    )
    for panel, rows in rows_by_panel.items():
        write_jsonl(root / panel / "scored-items.jsonl", rows)


class AnalyzePrefFilter128Test(unittest.TestCase):
    def test_analysis_pairs_rows_reports_transitions_buckets_and_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_rows = {}
            arm_rows = {}
            for panel in VALIDATION_PANELS:
                baseline_rows[panel] = [
                    scored_row(f"{panel}-g-1", "yes please", False, target_rank=3, count=4),
                    scored_row(f"{panel}-h-1", "go now", False),
                ]
                arm_rows[panel] = [
                    scored_row(f"{panel}-g-1", "yes please", True, target_rank=0, count=8),
                    scored_row(f"{panel}-h-1", "go now", False),
                ]
            baseline = root / "baseline"
            arm = root / "arm"
            escalation_baseline = root / "escalation-baseline"
            escalation_arm = root / "escalation-arm"
            write_entry(baseline, "filter", baseline_rows)
            write_entry(arm, "filter", arm_rows)
            write_entry(escalation_baseline, "escalate", baseline_rows)
            write_entry(escalation_arm, "escalate", baseline_rows)
            document = analyze(
                baseline,
                arm,
                root / "out",
                escalation_baseline_entry=escalation_baseline,
                escalation_arm_b_entry=escalation_arm,
                bootstrap_draws=20,
                require_full_panels=False,
            )
            primary = document["primary_b_vs_tail"]
            self.assertTrue(document["ship_gate"]["ship"])
            self.assertEqual(50.0, primary["comparison"]["mean_diff_points"])
            self.assertEqual(1, primary["exact_at_3_transitions"]["val-long-u"]["rescued"])
            self.assertEqual(0, primary["exact_at_3_transitions"]["val-long-u"]["lost"])
            bucket = primary["baseline_measurements"]["val-long-u"]["buckets"]["rank_4_to_10"]
            self.assertEqual(1, bucket["rows"])
            self.assertEqual(4 / 128, bucket["gold_mean_empirical_draw_share"])
            self.assertEqual(-0.7, bucket["gold_mean_seqlogprob"])
            self.assertEqual(0.0, document["escalation"]["delta_points"])
            self.assertTrue((root / "out" / "pref-filter128-analysis.json").is_file())
            self.assertTrue((root / "out" / "pref-filter128-analysis.md").is_file())

    def test_analysis_refuses_different_code_commits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = {panel: [scored_row(f"{panel}-g-1", "yes please", False)] for panel in VALIDATION_PANELS}
            baseline = root / "baseline"
            arm = root / "arm"
            write_entry(baseline, "filter", rows)
            write_entry(arm, "filter", rows)
            summary_path = arm / "evaluation-summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["commit"] = "other-commit"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(Exception, "commit differs"):
                analyze(baseline, arm, root / "out", bootstrap_draws=2, require_full_panels=False)

    def test_miss_buckets_include_one_word_absent(self):
        row = scored_row("row", "yes please", False)
        row["ranked"][0] = candidate("yes thanks")
        self.assertEqual("pool_absent_one_word", miss_bucket(row))
        row["ranked"][0] = candidate("completely different answer")
        self.assertEqual("pool_absent_other", miss_bucket(row))


if __name__ == "__main__":
    unittest.main()
