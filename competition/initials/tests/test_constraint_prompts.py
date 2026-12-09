import random
import unittest

from competition.initials.data.constraint_prompts import (
    FAMILIES,
    choose_checks,
    copy_failing_check,
    direct_candidates,
    instruction_text,
    make_check,
    requirement_block,
    rewrite_candidates,
    select_candidates,
    select_direct_candidates,
)
from competition.initials.data.distill_prompts import OverlapCheck
from competition.initials.data.general import normalized_key
from competition.initials.evaluation.constraints import check_constraint, constraints_pass


def message(message_id, parent_id, text, role="prompter", tree=None, rank=None):
    return {
        "message_id": message_id,
        "parent_id": parent_id,
        "text": text,
        "role": role,
        "lang": "en",
        "review_result": True,
        "deleted": False,
        "rank": rank,
        "synthetic": False,
        "message_tree_id": tree or message_id,
        "detoxify": {},
        "source_split": "train",
    }


def passing_answer(check):
    kind = check["type"]
    if kind == "punctuation:no_comma":
        return "a plain answer"
    if kind == "length_constraints:number_words":
        if check["relation"] == "at least":
            return " ".join(["word"] * int(check["num_words"]))
        return "short answer"
    if kind == "keywords:existence":
        return " ".join(check["keywords"])
    if kind == "keywords:forbidden_words":
        return "a clean answer"
    if kind == "keywords:frequency":
        return " ".join([check["keyword"]] * int(check["frequency"]))
    if kind == "keywords:letter_frequency":
        return str(check["letter"]) * int(check["let_frequency"])
    if kind == "detectable_format:number_bullet_lists":
        return "\n".join("- item" for _ in range(int(check["num_bullets"])))
    if kind == "length_constraints:number_paragraphs":
        return "\n***\n".join(f"part {index}" for index in range(int(check["num_paragraphs"])))
    if kind == "change_case:english_lowercase":
        return "lower case answer"
    if kind == "change_case:english_capital":
        return "UPPER CASE ANSWER"
    if kind == "change_case:capital_word_frequency":
        return " ".join(["KEY"] * int(check["capital_frequency"]))
    if kind == "startend:end_checker":
        return "the reply ends here. " + str(check["end_phrase"])
    if kind == "detectable_format:number_highlighted_sections":
        return " ".join(f"*part{index}*" for index in range(int(check["num_highlights"])))
    if kind == "detectable_format:multiple_sections":
        return "\n".join(
            f"{check['section_spliter']} {index} text" for index in range(1, int(check["num_sections"]) + 1)
        )
    if kind == "startend:quotation":
        return '"a quoted answer"'
    raise AssertionError(kind)


def violating_answer(check):
    kind = check["type"]
    if kind == "punctuation:no_comma":
        return "a bad, answer"
    if kind == "length_constraints:number_words":
        if check["relation"] == "at least":
            return "short"
        return " ".join(["word"] * (int(check["num_words"]) + 1))
    if kind == "keywords:existence":
        return "none of the required terms"
    if kind == "keywords:forbidden_words":
        return "this uses " + str(check["forbidden_words"][0])
    if kind == "keywords:frequency":
        return str(check["keyword"])
    if kind == "keywords:letter_frequency":
        return "zzz"
    if kind == "detectable_format:number_bullet_lists":
        count = int(check["num_bullets"])
        return "\n".join("- item" for _ in range(count + 1))
    if kind == "length_constraints:number_paragraphs":
        return "one paragraph"
    if kind == "change_case:english_lowercase":
        return "Lowercase FAILS"
    if kind == "change_case:english_capital":
        return "upper fails"
    if kind == "change_case:capital_word_frequency":
        return "no capitalized words"
    if kind == "startend:end_checker":
        return "the wrong ending"
    if kind == "detectable_format:number_highlighted_sections":
        return "nothing highlighted"
    if kind == "detectable_format:multiple_sections":
        return f"{check['section_spliter']} 1 only"
    if kind == "startend:quotation":
        return "not quoted"
    raise AssertionError(kind)


class ConstraintPromptsTest(unittest.TestCase):
    def test_every_family_round_trips_through_the_checker(self):
        self.assertIn("startend:quotation", FAMILIES)
        for position, family in enumerate(FAMILIES):
            with self.subTest(family=family):
                check = make_check(family, random.Random(100 + position))
                self.assertTrue(check_constraint(passing_answer(check), check))
                self.assertFalse(check_constraint(violating_answer(check), check))
                self.assertTrue(constraints_pass(passing_answer(check), [check]))
                self.assertTrue(instruction_text(check, position).strip())

    def test_constraint_choice_and_requirement_text_are_deterministic(self):
        first = choose_checks(42, "row-1")
        second = choose_checks(42, "row-1")
        self.assertEqual(first, second)
        self.assertIn(len(first), {1, 2})
        self.assertEqual(requirement_block(first, 42, "row-1"), requirement_block(first, 42, "row-1"))
        self.assertIn("Additional requirement", requirement_block(first, 42, "row-1"))

    def test_rewrite_constraint_rejects_a_verbatim_copy(self):
        for answer in ("First, copy this text.", "FIRST COPY THIS TEXT", "plain lowercase copy"):
            with self.subTest(answer=answer):
                check = copy_failing_check(answer, 42, "row-rewrite")
                self.assertIsNotNone(check)
                self.assertFalse(check_constraint(answer, check))

    def test_selection_is_deterministic_and_disjoint(self):
        rows = [
            message(
                "keep", None, "A fully self contained question about growing tomatoes in containers?", tree="keep-tree"
            ),
            message("eval", None, "heldout evaluation prompt", tree="eval-tree"),
            message(
                "spanish", None, "Another self contained question about weekend travel plans?", tree="spanish-tree"
            ),
            message(
                "distill", None, "A prompt already used in the replay pool with enough detail?", tree="distill-tree"
            ),
            message(
                "other", None, "A different self contained question about repairing a bicycle?", tree="other-tree"
            ),
        ]
        candidates, _stats = direct_candidates(rows)
        overlap = OverlapCheck(["heldout evaluation prompt"])
        excluded = {"spanish-tree"}
        excluded_texts = {normalized_key("A prompt already used in the replay pool with enough detail?")}
        first, stats = select_candidates(candidates, overlap, excluded, excluded_texts, 2, 42, "direct", False, False)
        second, _ = select_candidates(candidates, overlap, excluded, excluded_texts, 2, 42, "direct", False, False)
        self.assertEqual([item["message_id"] for item in first], [item["message_id"] for item in second])
        self.assertEqual({item["message_id"] for item in first}, {"keep", "other"})
        self.assertEqual(stats["heldout_exact_dropped"], 1)
        self.assertEqual(stats["excluded_tree_dropped"], 1)
        self.assertEqual(stats["distill_text_dropped"], 1)

    def test_direct_selection_prefers_roots_and_uses_disjoint_followup_filler(self):
        rows = [
            message("root", None, "A self contained root question about repairing a bicycle?", tree="root-tree"),
            message("parent", None, "short", tree="follow-tree"),
            message(
                "follow",
                "parent",
                "A detailed follow-up question about watering tomatoes in containers?",
                tree="follow-tree",
            ),
            message(
                "overlap-follow",
                "parent",
                "A detailed follow-up question about pruning tomato plants?",
                tree="follow-tree",
            ),
        ]
        candidates, _stats = direct_candidates(rows)
        overlap = OverlapCheck([])
        excluded_texts = {
            normalized_key("A self contained root question about repairing a bicycle?"),
            normalized_key("A detailed follow-up question about pruning tomato plants?"),
        }
        selected, stats = select_direct_candidates(candidates, overlap, set(), excluded_texts, 2, 42)
        self.assertEqual({item["message_id"] for item in selected}, {"root", "follow"})
        self.assertEqual(stats["root_selected"], 1)
        self.assertEqual(stats["followup_selected"], 1)
        self.assertEqual(stats["distill_text_dropped"], 1)

    def test_rewrite_candidates_keep_first_reply_text(self):
        rows = [
            message("root", None, "Write a short note about Tuesday.", tree="tree"),
            message(
                "reply",
                "root",
                "Tuesday, we should meet at ten in the north office.",
                role="assistant",
                tree="tree",
                rank=1,
            ),
        ]
        candidates, stats = rewrite_candidates(rows)
        self.assertEqual(stats["candidates"], 1)
        self.assertEqual(candidates[0]["answer"], "Tuesday, we should meet at ten in the north office.")
        self.assertEqual(candidates[0]["rank"], 1)
        rows[1]["text"] = 'A quoted block """ must not become a delimiter in the rewrite prompt.'
        candidates, stats = rewrite_candidates(rows)
        self.assertEqual(stats["candidates"], 0)


if __name__ == "__main__":
    unittest.main()
