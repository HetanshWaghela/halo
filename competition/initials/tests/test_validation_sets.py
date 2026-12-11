import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.initials.common.letters import letters_for
from competition.initials.data.build import main as build_v1_main
from competition.initials.data.build_v2 import V2Seed
from competition.initials.data.build_v2 import main as build_v2_main
from competition.initials.data.contamination import normalize_words, unique_token_sets
from competition.initials.data.exclusions import (
    check_jsonl_dialogue_exclusions,
    filter_pools_by_dialogue_exclusions,
    load_dialogue_exclusions,
    write_dialogue_exclusions,
)
from competition.initials.data.validation_sets import (
    ValidationQuota,
    ValidationSpec,
    collect_candidate_groups,
    panel_stats,
    primary_rejection_reason,
    select_rows_for_spec,
    validation_row_object,
    validation_specs,
)


def row(source, dialogue_id, turn_index, target, history=(("A", "Earlier turn."),), letters=None, group=None):
    return V2Seed(
        source=source,
        license_name="CC0-1.0",
        group=group or f"{source}-{dialogue_id}",
        split="train",
        scenario_group=f"{source}:scenario",
        dialogue_id=dialogue_id,
        turn_index=turn_index,
        target=target,
        history=tuple(history),
        letters=letters_for(target) if letters is None else letters,
        speaker_role="user" if source in {"taskmaster2", "multiwoz22"} else "speaker1",
    )


def build_test_index(texts):
    normalized = {normalize_words(text) for text in texts if normalize_words(text)}
    variants, index = unique_token_sets(normalized)
    return normalized, variants, index


class ValidationSetsTest(unittest.TestCase):
    def test_gate300_spec_has_required_domain_and_length_totals(self):
        spec = validation_specs()["gate300"]
        self.assertEqual(spec.rows, 300)
        service = sum(quota.count for quota in spec.quotas if quota.domain == "service")
        aac_everyday = sum(quota.count for quota in spec.quotas if quota.domain in {"aac", "everyday"})
        self.assertEqual(service, 150)
        self.assertEqual(aac_everyday, 150)
        self.assertEqual(sum(quota.count for quota in spec.quotas if quota.domain == "aac"), 75)
        self.assertEqual(sum(quota.count for quota in spec.quotas if quota.domain == "everyday"), 75)
        for start, end, expected in ((1, 3, 75), (4, 9, 150), (10, 25, 75)):
            total = sum(quota.count for quota in spec.quotas if quota.min_words == start and quota.max_words == end)
            self.assertEqual(total, expected)

    def test_quality_gate_rejection_reasons(self):
        test_texts, variants, index = build_test_index(
            {"please book a table for two people tonight later", "exact panel target"}
        )
        good = row("personachat", "d1", 1, "I can help with that.")
        self.assertIsNone(primary_rejection_reason(good, test_texts, variants, index))

        bad_letters = row("personachat", "d1", 1, "I can help with that.", letters="x y")
        self.assertEqual(
            primary_rejection_reason(bad_letters, test_texts, variants, index), "letter_checker_unrepresentable"
        )
        empty = row("personachat", "d1", 1, "I can help with that.", history=())
        self.assertEqual(primary_rejection_reason(empty, test_texts, variants, index), "empty_context")
        copied = row("personachat", "d1", 1, "I am fine.", (("A", "i am fine"),))
        self.assertEqual(primary_rejection_reason(copied, test_texts, variants, index), "target_copies_context")
        copied_part = row(
            "personachat",
            "d1",
            1,
            "copy this phrase exactly",
            (("A", "well copy this phrase exactly please"),),
        )
        self.assertEqual(primary_rejection_reason(copied_part, test_texts, variants, index), "target_copies_context")
        short_answer = row("personachat", "d1", 1, "yes", (("A", "yes we can"),))
        self.assertIsNone(primary_rejection_reason(short_answer, test_texts, variants, index))
        exact = row("personachat", "d1", 1, "Exact panel target!")
        self.assertEqual(primary_rejection_reason(exact, test_texts, variants, index), "test_panel_exact_target")
        near = row("personachat", "d1", 1, "please book a table for two people tonight now")
        self.assertEqual(primary_rejection_reason(near, test_texts, variants, index), "test_panel_near_duplicate")

    def test_collect_candidate_groups_counts_primary_reasons(self):
        pools = {
            "personachat": [
                row("personachat", "keep", 1, "I can help with that."),
                row("personachat", "empty", 1, "I can help with that.", history=()),
            ],
            "taskmaster2": [row("taskmaster2", "forbidden", 1, "I can help with that.")],
        }
        groups, stats = collect_candidate_groups(pools, {("taskmaster2", "forbidden")}, set())
        self.assertEqual(sorted(groups), [("personachat", "keep")])
        self.assertEqual(stats["rows_considered"], 3)
        self.assertEqual(stats["rows_skipped_forbidden_dialogue"], 1)
        self.assertEqual(stats["rejections_by_reason"], {"empty_context": 1})
        self.assertEqual(stats["rows_eligible"], 1)

    def test_selection_is_deterministic_and_caps_dialogue_rows(self):
        groups = {}
        for dialogue in range(4):
            key = ("taskmaster2", f"d{dialogue}")
            groups[key] = [
                row("taskmaster2", f"d{dialogue}", turn, "yes please", group=f"tm2-{dialogue:06d}")
                for turn in range(3)
            ]
        spec = ValidationSpec("test", (ValidationQuota("service:1-3", 4, "service", 1, 3),))
        used = set()
        first, first_stats = select_rows_for_spec(groups, spec, 42, used)
        self.assertEqual(len(first), 4)
        self.assertLessEqual(max(first_stats["rows_per_dialogue"]), 2)
        self.assertEqual(len(used), 2)
        second_used = set()
        second, _ = select_rows_for_spec(groups, spec, 42, second_used)
        self.assertEqual([(item.source, item.key) for item in first], [(item.source, item.key) for item in second])

    def test_validation_row_uses_evaluation_panel_shape(self):
        seed_row = row("aac-turk", "turk_train_1", 1, "I am ready.")
        output = validation_row_object(seed_row, "gate300")
        self.assertEqual(set(output), {"id", "messages", "meta"})
        self.assertEqual([message["role"] for message in output["messages"]], ["user", "assistant"])
        self.assertEqual(output["messages"][-1]["content"], "I am ready.")
        self.assertEqual(output["meta"]["split"], "validation")
        self.assertEqual(output["meta"]["panel"], "gate300")
        self.assertEqual(output["meta"]["validation_domain"], "aac")
        self.assertEqual(output["meta"]["target_words"], 3)
        self.assertIn("Conversation so far:", output["messages"][0]["content"])
        self.assertIn("Letters:", output["messages"][0]["content"])

    def test_panel_stats_counts_domains_lengths_and_dialogues(self):
        rows = [
            validation_row_object(row("aac-turk", "d1", 1, "yes please"), "gate300"),
            validation_row_object(row("taskmaster2", "d2", 1, "I need a taxi now."), "gate300"),
        ]
        stats = panel_stats(rows)
        self.assertEqual(stats["rows"], 2)
        self.assertEqual(stats["unique_dialogues"], 2)
        self.assertEqual(stats["by_domain"], {"aac": 1, "service": 1})
        self.assertEqual(stats["by_length_bucket"], {"1-3": 1, "4-9": 1})

    def test_dialogue_exclusion_file_roundtrip_and_pool_filter(self):
        keys = {("taskmaster2", "dlg-b"), ("personachat", "dlg-a")}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "exclude.txt"
            write_dialogue_exclusions(path, keys)
            self.assertEqual(load_dialogue_exclusions(path), keys)
        pools = {
            "taskmaster2": [
                row("taskmaster2", "dlg-b", 1, "drop one"),
                row("taskmaster2", "dlg-b", 2, "drop two"),
                row("taskmaster2", "dlg-c", 1, "keep"),
            ]
        }
        filtered, stats = filter_pools_by_dialogue_exclusions(pools, keys)
        self.assertEqual([item.target for item in filtered["taskmaster2"]], ["keep"])
        self.assertEqual(stats["rows_dropped"], 2)
        self.assertEqual(stats["dialogues_matched"], 1)
        self.assertEqual(stats["by_source"]["taskmaster2"]["rows_after"], 1)

    def test_jsonl_exclusion_check_counts_matching_rows_and_dialogues(self):
        rows = [
            {"id": "a", "messages": [], "meta": {"source": "taskmaster2", "dialogue_id": "dlg-b"}},
            {"id": "b", "messages": [], "meta": {"source": "taskmaster2", "dialogue_id": "dlg-c"}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            result = check_jsonl_dialogue_exclusions(path, {("taskmaster2", "dlg-b")})
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["distinct_dialogues"], 2)
        self.assertEqual(result["matching_rows"], 1)
        self.assertEqual(result["matching_dialogues"], 1)

    def test_v2_builder_cli_accepts_dialogue_exclusions(self):
        manifest = {
            "mixture": {"selected_rows": 0},
            "rows_by_source": {},
            "input_form_counts": {},
            "one_word_target_share": 0.0,
            "splits": {},
            "manifest_sha256": "0" * 64,
        }
        argv = [
            "build_v2",
            "--cache",
            "cache",
            "--output",
            "out",
            "--exclude-dialogues",
            "exclude.txt",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch("competition.initials.data.build_v2.build_v2", return_value=manifest) as build,
        ):
            build_v2_main()
        self.assertEqual(build.call_args.kwargs["exclude_dialogues"], Path("exclude.txt"))

    def test_v1_builder_cli_accepts_dialogue_exclusions(self):
        manifest = {
            "counts": {
                "rows_by_source_split": {},
                "taskmaster2_movie_dialogues_excluded": 0,
                "general_rows_shortfall": 0,
            },
            "splits": {},
            "manifest_sha256": "0" * 64,
        }
        argv = [
            "build",
            "--cache",
            "cache",
            "--exclude-dialogues",
            "exclude.txt",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch("competition.initials.data.build.build", return_value=manifest) as build,
        ):
            build_v1_main()
        self.assertEqual(build.call_args.kwargs["exclude_dialogues"], Path("exclude.txt"))


if __name__ == "__main__":
    unittest.main()
