import unittest

from competition.initials.data.build import (
    MAX_TARGET_COPIES,
    RowSeed,
    dedupe_and_cap_rows,
    length_percentiles,
    word_count,
)


def seed_row(key: str, target: str, history=(), letters="") -> RowSeed:
    group, turn = key.rsplit("-t", 1)
    return RowSeed(
        source="test",
        license_name="CC0-1.0",
        group=group,
        split="train",
        scenario_group="test:scenario",
        dialogue_id=group,
        turn_index=int(turn),
        target=target,
        history=tuple(history),
        letters=letters,
    )


class DataBuildTest(unittest.TestCase):
    def test_dedupe_and_cap_human_rows(self):
        rows = [
            seed_row(f"g000001-t{i:02d}", "Okay.", history=(("A", f"Prompt {i}"),), letters="o")
            for i in range(MAX_TARGET_COPIES + 1)
        ]
        rows.extend(rows[0:1])
        rows.append(seed_row("g000002-t00", "Different.", history=(("A", "Hi"),), letters="d"))
        kept, stats = dedupe_and_cap_rows(rows, 42, "test-cap")
        self.assertEqual(stats["before"], len(rows))
        self.assertEqual(stats["exact_prompt_target_duplicates_dropped"], 1)
        self.assertEqual(stats["target_cap_rows_dropped"], 1)
        self.assertEqual(len(kept), MAX_TARGET_COPIES + 1)
        self.assertEqual(stats["unique_normalized_targets"], 2)

    def test_length_percentiles_use_scorer_words(self):
        rows = [seed_row(f"g000001-t{i:02d}", "one two three!") for i in range(4)]
        rows.append(seed_row("g000001-t10", "one"))
        self.assertEqual(word_count("one, two; three!"), 3)
        self.assertEqual(length_percentiles(rows), {"p50": 3, "p90": 3, "p99": 3, "max": 3})


if __name__ == "__main__":
    unittest.main()
