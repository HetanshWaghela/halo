import unittest
from collections import Counter

from competition.initials.data.build_v2 import (
    V2Seed,
    apply_first_sentence_targets,
    cap_agent_rows,
    form_for_row,
    rows_from_dialogue,
    select_mixture,
    v2_drop_reason,
    word_slots,
)
from competition.initials.data.dialogues import Dialogue


def row(key, target, history=(), role="user", source="test"):
    group, turn = key.rsplit("-t", 1)
    return V2Seed(
        source=source,
        license_name="CC0-1.0",
        group=group,
        split="train",
        scenario_group="test:s",
        dialogue_id=group,
        turn_index=int(turn),
        target=target,
        history=tuple(history),
        letters="",
        speaker_role=role,
    )


class BuildV2Test(unittest.TestCase):
    def test_history_labels_are_relative_to_target_speaker(self):
        dialogue = Dialogue(
            "sgd", "x", "d", "s", (("writer", "I need help."), ("other", "Sure."), ("writer", "Thanks."))
        )
        rows = list(rows_from_dialogue(dialogue, "g-000001", "train"))
        self.assertEqual(rows[1].speaker_role, "agent")
        self.assertEqual(rows[1].history, (("A", "I need help."),))
        self.assertEqual(rows[2].history, (("B", "I need help."), ("A", "Sure.")))

    def test_first_sentence_keeps_context_whole(self):
        original = row("g-t00", "One sentence. Another sentence.", (("A", "Full earlier turn. Another sentence."),))
        original = type(original)(**{**original.__dict__, "letters": "o s a s"})
        changed = apply_first_sentence_targets([original], 42, 1.0)[0]
        self.assertEqual(changed.target, "One sentence.")
        self.assertEqual(changed.history, original.history)
        self.assertEqual(changed.target_form, "first_sentence")

    def test_one_word_filter_keeps_contextual_replies(self):
        self.assertIsNone(v2_drop_reason(row("g-t00", "Sure.", (("A", "Can you?"),))))
        self.assertIsNone(v2_drop_reason(row("g-t00", "Sure.")))
        self.assertEqual(v2_drop_reason(row("g-t00", "Uh", (("A", "Can you?"),))), "one_word_target")
        self.assertEqual(v2_drop_reason(row("g-t00", "Pardon?")), "one_word_target")

    def test_agent_cap_uses_stable_hash(self):
        rows = [row(f"g-t{i:02d}", f"User row {i}.", role="user") for i in range(10)]
        rows += [row(f"g-t{i:02d}", f"Agent row {i}.", role="agent") for i in range(10, 20)]
        capped = cap_agent_rows(rows, 42, "test")
        self.assertLessEqual(sum(1 for item in capped if item.speaker_role == "agent") / len(capped), 0.36)

    def test_repeat_cap_depends_on_target_length(self):
        rows = [row(f"g-t{i:02d}", "Yes.", (("A", f"Question {i}"),)) for i in range(20)]
        rows += [row(f"g-t{i:02d}", "This is a longer target.", (("A", f"Question {i}"),)) for i in range(20, 30)]
        selected, stats = select_mixture({"test": rows}, {"test": 100}, 42, 25, ["test"])
        counts = Counter(item.target for item in selected)
        self.assertEqual(counts["Yes."], 15)
        self.assertEqual(counts["This is a longer target."], 5)

    def test_input_form_shares_are_stable(self):
        item = row("g-t00", "I need help.")
        self.assertEqual(form_for_row(item, 42, {"clean": 1.0, "slots": 0.0, "keyboard": 0.0, "count": 0.0}), "clean")

    def test_word_slots_lengthen_existing_positions(self):
        item = row("g-t00", "I need room 101.")
        object.__setattr__(item, "letters", "i n r 101")
        slots = word_slots(item, Counter({"need": 1}), 42).split()
        self.assertEqual(len(slots), 4)
        self.assertEqual(slots[0], "i")
        self.assertTrue(any(len(part) > 1 for part in slots))


if __name__ == "__main__":
    unittest.main()
