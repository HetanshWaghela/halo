"""User-controlled correction simulation with monotone working drafts."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ._compat import letters_for, slots_match
from .repair import alpha_runs, alpha_slot_positions, initial_key_presses, letters_with_spelled_words
from .text_units import normalize_words

VISIBLE_SUGGESTIONS = 3


def word_tokens(text: str) -> list[str]:
    words = normalize_words(text)
    return words.split() if words else []


def word_edit_distance(left: str, right: str) -> int:
    """Levenshtein distance over normalized word tokens."""
    source = word_tokens(left)
    target = word_tokens(right)
    if source == target:
        return 0
    previous = list(range(len(target) + 1))
    for row, source_word in enumerate(source, 1):
        current = [row]
        for column, target_word in enumerate(target, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (source_word != target_word),
                )
            )
        previous = current
    return previous[-1]


def alpha_run_spans(text: str) -> list[tuple[int, int, str]]:
    return [(match.start(), match.end(), match.group()) for match in re.finditer(r"[^\W\d_]+", text, re.UNICODE)]


def replace_alpha_run(text: str, index: int, replacement: str) -> str:
    spans = alpha_run_spans(text)
    if index < 0 or index >= len(spans):
        raise IndexError(f"alphabetic run index {index} is outside the text")
    start, end, _old = spans[index]
    return text[:start] + replacement + text[end:]


def exact_normalized(left: str, right: str) -> bool:
    return normalize_words(left) == normalize_words(right)


def unique_texts(texts: list[str]) -> list[str]:
    seen = set()
    output = []
    for text in texts:
        cleaned = " ".join(str(text).strip().split())
        key = normalize_words(cleaned)
        if not cleaned or key in seen:
            continue
        seen.add(key)
        output.append(cleaned)
    return output


def closest_text(target: str, texts: list[str]) -> str:
    if not texts:
        return ""
    return min(texts, key=lambda text: (word_edit_distance(target, text), texts.index(text)))


def correct_alpha_positions(target: str, candidate: str) -> set[int]:
    target_runs = alpha_runs(target)
    candidate_runs = alpha_runs(candidate)
    return {
        index
        for index, word in enumerate(target_runs)
        if index < len(candidate_runs) and candidate_runs[index].casefold() == word.casefold()
    }


def first_unlocked_wrong_alpha_run(target: str, candidate: str, locked: set[int]) -> tuple[int, str] | None:
    target_runs = alpha_runs(target)
    candidate_runs = alpha_runs(candidate)
    for index, word in enumerate(target_runs):
        if index in locked:
            continue
        if index >= len(candidate_runs) or candidate_runs[index].casefold() != word.casefold():
            return index, word
    return None


def literal_one_word_edit(target: str, candidates: list[str]) -> dict[str, Any] | None:
    """Find a visible candidate that needs exactly one alphabetic-word replacement."""
    target_runs = alpha_runs(target)
    best = None
    for candidate_rank, candidate in enumerate(candidates[:VISIBLE_SUGGESTIONS], 1):
        candidate_runs = alpha_runs(candidate)
        if len(candidate_runs) != len(target_runs):
            continue
        differences = [
            index for index, word in enumerate(target_runs) if candidate_runs[index].casefold() != word.casefold()
        ]
        if len(differences) != 1:
            continue
        index = differences[0]
        replacement_runs = alpha_run_spans(target)
        replacement = replacement_runs[index][2] if index < len(replacement_runs) else target_runs[index]
        row = {
            "candidate": candidate,
            "candidate_rank": candidate_rank,
            "word_index": index,
            "old_word": candidate_runs[index],
            "replacement": replacement,
            "edited": replace_alpha_run(candidate, index, replacement),
        }
        if best is None or candidate_rank < int(best["candidate_rank"]):
            best = row
    return best


def literal_edit_actions(replacement: str) -> int:
    """Charge one edit action plus the characters after the already typed initial."""
    return 1 + max(len(replacement) - 1, 0)


def exact_alpha_words_match(text: str, letters: str, exact_alpha_indices: set[int] | frozenset[int] | None) -> bool:
    if not exact_alpha_indices:
        return True
    symbols = letters.split()
    positions = alpha_slot_positions(letters)
    runs = alpha_runs(text)
    for alpha_index in exact_alpha_indices:
        if alpha_index < 0 or alpha_index >= len(positions) or alpha_index >= len(runs):
            return False
        expected = symbols[positions[alpha_index]].casefold()
        if runs[alpha_index].casefold() != expected:
            return False
    return True


def letters_honored(text: str, letters: str) -> bool:
    if any(len(symbol) > 1 for symbol in letters.split()):
        return slots_match(text, letters)
    return letters_for(text) == letters


def fixed_pool_query(initial_texts: list[str]) -> Callable[[str, set[int] | None, set[str] | None], list[str]]:
    ordered = unique_texts(initial_texts)

    def query(
        spelled_letters: str, exact_alpha: set[int] | None = None, rejected: set[str] | None = None
    ) -> list[str]:
        banned = rejected or set()
        return [
            text
            for text in ordered
            if normalize_words(text) not in banned
            and letters_honored(text, spelled_letters)
            and exact_alpha_words_match(text, spelled_letters, exact_alpha)
        ]

    return query


@dataclass
class CorrectionState:
    letters: str
    draft: str
    locked: set[int]
    rejected: set[str]

    def reject(self, text: str) -> None:
        key = normalize_words(text)
        if key:
            self.rejected.add(key)

    def visible(self, texts: list[str]) -> list[str]:
        return [text for text in unique_texts(texts) if normalize_words(text) not in self.rejected]


def _ranked_texts(ranked: list[Any]) -> list[str]:
    texts = []
    for row in ranked:
        if isinstance(row, dict):
            texts.append(str(row.get("text", "")))
        else:
            texts.append(str(row))
    return unique_texts(texts)


def simulate_monotone_correction(
    target: str,
    letters: str,
    initial_ranked: list[Any],
    query: Callable[[str, set[int] | None, set[str] | None], list[str]],
    max_steps: int,
    visible_k: int = VISIBLE_SUGGESTIONS,
) -> dict[str, Any]:
    """Simulate correction actions under a user-controlled working-draft rule.

    The oracle user picks the closest visible frame, types correct characters, and never
    rejects the target. The system keeps correct positional words locked, bans rejected
    surfaces, and changes only the active wrong word when updating the working draft.
    """
    initial_texts = _ranked_texts(initial_ranked)
    initial_best = initial_texts[0] if initial_texts else ""
    initial_distance = word_edit_distance(target, initial_best)
    events: list[dict[str, Any]] = []
    distances = [initial_distance]
    regression_events: list[dict[str, Any]] = []
    lock_violations: list[dict[str, Any]] = []
    letter_violations: list[dict[str, Any]] = []
    rejected_returns: list[dict[str, Any]] = []
    correct_actions = 0

    def check_regression(action: str, before: int, text: str) -> None:
        after = word_edit_distance(target, text)
        distances.append(after)
        if after > before:
            regression_events.append({"action": action, "before": before, "after": after, "best": text})

    def finish(success: bool, reason: str, charged: int, draft: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
        final_distance = word_edit_distance(target, draft)
        return {
            "schema": 1,
            "success": success,
            "stop_reason": reason,
            "success_step": charged if success else None,
            "charged_actions": charged,
            "success_after_charged_actions": {
                "1": bool(success and charged <= 1),
                "2": bool(success and charged <= 2),
            },
            "initial": {"best": initial_best, "best_distance": initial_distance, "target_in_top3": False},
            "final": {"best": draft, "best_distance": final_distance},
            "distances": distances,
            "correct_actions": correct_actions,
            "regression_events": regression_events,
            "regression_action_share": len(regression_events) / correct_actions if correct_actions else 0.0,
            "locked_word_violations": lock_violations,
            "typed_letter_violations": letter_violations,
            "rejected_returns": rejected_returns,
            "events": events,
            "steps": steps,
            "key_presses": initial_key_presses(letters) + charged,
            "actions": initial_key_presses(letters) + charged,
            "target_characters": len(target),
            "keystroke_saving": 1.0 - (initial_key_presses(letters) + charged) / len(target) if target else 0.0,
        }

    visible = initial_texts[:visible_k]
    if any(exact_normalized(target, text) for text in visible):
        result = finish(True, "initial-hit", 0, target, [])
        result["initial"]["target_in_top3"] = True
        return result

    literal = literal_one_word_edit(target, visible)
    if literal is not None:
        charged = literal_edit_actions(str(literal["replacement"]))
        correct_actions += charged
        events.append({"type": "literal-one-word-edit", **literal, "charged_actions": charged})
        check_regression("literal-one-word-edit", initial_distance, str(literal["edited"]))
        return finish(True, "literal-one-word-edit", charged, str(literal["edited"]), [])

    if not visible:
        return finish(False, "no-initial-candidates", 0, initial_best, [])

    draft = closest_text(target, visible)
    charged = 1
    correct_actions += 1
    events.append({"type": "choose-closest-frame", "text": draft, "charged_actions": charged})
    check_regression("choose-closest-frame", initial_distance, draft)
    locked = correct_alpha_positions(target, draft)
    rejected = {normalize_words(text) for text in visible if not exact_normalized(target, text) and text != draft}
    state = CorrectionState(letters=letters, draft=draft, locked=set(locked), rejected=rejected)
    confirmed = {
        index: alpha_runs(state.draft)[index] for index in state.locked if index < len(alpha_runs(state.draft))
    }
    revealed: dict[int, str] = {}
    active_index: int | None = None
    active_word = ""
    active_length = 0
    steps: list[dict[str, Any]] = []
    stop_reason = "step-limit"

    for step in range(1, max_steps + 1):
        while active_index is None:
            wrong = first_unlocked_wrong_alpha_run(target, state.draft, state.locked)
            if wrong is None:
                stop_reason = "no-repairable-difference"
                break
            active_index, active_word = wrong
            active_length = 1
        if active_index is None:
            break
        before_distance = word_edit_distance(target, state.draft)
        before_locked_words = {
            index: alpha_runs(state.draft)[index] for index in state.locked if index < len(alpha_runs(state.draft))
        }
        active_length = min(active_length + 1, len(active_word))
        revealed[active_index] = active_word[:active_length]
        charged += 1
        correct_actions += 1
        spelled_letters = letters_with_spelled_words(letters, {**confirmed, **revealed})
        exact_alpha = set(state.locked)
        if active_length >= len(active_word):
            exact_alpha.add(active_index)
        exact_alpha.update(
            index for index, prefix in revealed.items() if len(prefix) >= len(alpha_runs(target)[index])
        )
        response = list(query(spelled_letters, exact_alpha, set(state.rejected)) or [])
        response = unique_texts(response)
        for text in response:
            if normalize_words(text) in state.rejected:
                rejected_returns.append({"step": step, "text": text})
            if not letters_honored(text, spelled_letters):
                letter_violations.append({"step": step, "text": text, "letters": spelled_letters})
            if not exact_alpha_words_match(text, spelled_letters, exact_alpha):
                lock_violations.append({"step": step, "text": text, "exact_alpha": sorted(exact_alpha)})
        donors = []
        draft_runs = alpha_runs(state.draft)
        for donor in response[:visible_k]:
            donor_runs = alpha_runs(donor)
            if len(donor_runs) != len(draft_runs) or active_index >= len(donor_runs):
                continue
            patched = replace_alpha_run(state.draft, active_index, donor_runs[active_index])
            if letters_honored(patched, spelled_letters) and exact_alpha_words_match(
                patched, spelled_letters, exact_alpha
            ):
                donors.append(patched)
        candidates = unique_texts([*donors, *response])
        hit = any(exact_normalized(target, text) for text in candidates[:visible_k])
        if not donors and not hit:
            stop_reason = "no-valid-continuation"
            steps.append(
                {
                    "step": step,
                    "word_index": wrong[0],
                    "spelled": revealed[wrong[0]],
                    "letters": spelled_letters,
                    "hit": False,
                    "best": state.draft,
                    "exact_alpha": sorted(exact_alpha),
                }
            )
            break
        chosen = closest_text(target, donors[:visible_k]) if donors else state.draft
        if chosen and word_edit_distance(target, chosen) <= before_distance:
            state.draft = chosen
        state.locked.update(correct_alpha_positions(target, state.draft))
        current_for_confirm = alpha_runs(state.draft)
        confirmed.update(
            {
                index: current_for_confirm[index]
                for index in state.locked
                if index < len(current_for_confirm) and index not in revealed
            }
        )
        if active_length >= len(active_word):
            active_index = None
        new_wrong_visible = {
            normalize_words(text)
            for text in response[:visible_k]
            if not exact_normalized(target, text) and normalize_words(text) != normalize_words(state.draft)
        }
        state.rejected.update(key for key in new_wrong_visible if key)
        after_distance = word_edit_distance(target, state.draft)
        distances.append(after_distance)
        if after_distance > before_distance:
            regression_events.append(
                {
                    "action": "type-letter",
                    "step": step,
                    "before": before_distance,
                    "after": after_distance,
                    "best": state.draft,
                }
            )
        current_runs = alpha_runs(state.draft)
        for index, word in before_locked_words.items():
            if index >= len(current_runs) or current_runs[index].casefold() != word.casefold():
                lock_violations.append({"step": step, "word_index": index, "expected": word, "best": state.draft})
        events.append(
            {
                "type": "type-letter",
                "step": step,
                "word_index": active_index if active_index is not None else wrong[0],
                "spelled": revealed[wrong[0]],
                "letters": spelled_letters,
                "best": state.draft,
                "distance": after_distance,
                "charged_actions": charged,
            }
        )
        steps.append(
            {
                "step": step,
                "word_index": wrong[0],
                "spelled": revealed[wrong[0]],
                "letters": spelled_letters,
                "hit": hit,
                "best": state.draft,
                "exact_alpha": sorted(exact_alpha),
            }
        )
        if hit:
            charged += 1
            correct_actions += 1
            events.append({"type": "select", "text": target, "charged_actions": charged})
            return finish(True, "hit", charged, target, steps)

    return finish(False, stop_reason, charged, state.draft, steps)


def summarize_correction_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    runs = []
    for item in items:
        run = item.get("correction_sim") or item.get("correction") or item
        if isinstance(run, dict) and "charged_actions" in run:
            runs.append(run)
    count = len(runs)
    successful = [run for run in runs if run.get("success")]
    correct_actions = sum(int(run.get("correct_actions", 0)) for run in runs)
    regressions = sum(len(run.get("regression_events") or []) for run in runs)
    locked_violations = sum(len(run.get("locked_word_violations") or []) for run in runs)
    letter_violations = sum(len(run.get("typed_letter_violations") or []) for run in runs)
    rejected_returns = sum(len(run.get("rejected_returns") or []) for run in runs)
    initial_hits = sum(bool((run.get("initial") or {}).get("target_in_top3")) for run in runs)
    initial_misses = count - initial_hits
    rescued = [run for run in successful if not bool((run.get("initial") or {}).get("target_in_top3"))]
    return {
        "items": count,
        "successful": len(successful),
        "success_rate": len(successful) / count if count else 0.0,
        "initial_hits": initial_hits,
        "initial_misses": initial_misses,
        "rescued_initial_misses": len(rescued),
        "initial_miss_rescue_rate": len(rescued) / initial_misses if initial_misses else 0.0,
        "success_after_charged_actions": {
            "1": sum(1 for run in successful if int(run.get("charged_actions", 0)) <= 1) / count if count else 0.0,
            "2": sum(1 for run in successful if int(run.get("charged_actions", 0)) <= 2) / count if count else 0.0,
        },
        "rescue_after_charged_actions": {
            "1": sum(1 for run in rescued if int(run.get("charged_actions", 0)) <= 1) / initial_misses
            if initial_misses
            else 0.0,
            "2": sum(1 for run in rescued if int(run.get("charged_actions", 0)) <= 2) / initial_misses
            if initial_misses
            else 0.0,
        },
        "correct_actions": correct_actions,
        "regression_events": regressions,
        "regression_action_share": regressions / correct_actions if correct_actions else 0.0,
        "locked_word_violations": locked_violations,
        "typed_letter_violations": letter_violations,
        "rejected_returns": rejected_returns,
        "charged_actions": sum(int(run.get("charged_actions", 0)) for run in runs),
        "literal_edit_successes": sum(1 for run in successful if run.get("stop_reason") == "literal-one-word-edit"),
    }
