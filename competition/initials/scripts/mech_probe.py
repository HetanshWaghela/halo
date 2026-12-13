"""One-H100 mechanistic probe for the first-letter adapters."""

# ruff: noqa: T201
import json
import math
import os
import random
import re
import time
import traceback
import unicodedata
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from typing import Any

import modal
import torch

from competition.initials.common.letters import slot_units
from competition.initials.common.prompt import replace_prompt_letters
from competition.initials.evaluation.decoding import letters_match, max_tokens_for_letters
from competition.initials.evaluation.jsonl import sha256_file, write_json
from competition.initials.evaluation.rerank import rank_candidates
from competition.initials.evaluation.run import load_rows
from competition.initials.evaluation.scoring import exact_at_k
from competition.initials.evaluation.seqlogprob import candidates_from_sequences
from competition.initials.evaluation.text_units import normalize_words
from competition.initials.scripts.beam_eval import BASE_MODEL, REVISION, load_model_and_tokenizer, prompt_ids
from competition.initials.scripts.mech_layer_swap import (
    build_hybrid_adapter,
    verify_adapter_hashes,
    verify_hybrid_receipt,
)
from competition.initials.scripts.modal_app import image, image_digest, print_identity, repo_commit
from competition.initials.scripts.modal_serve import PINNED_FRESH_ADAPTER_SHA256

APP_NAME = "initials-mech-probe"
VOLUME_NAME = "initials-halo-runs"
TAIL_ADAPTER = Path("/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024")
CE_ADAPTER = Path("/mnt/halo/weighted-ce/wce-r10-arm-ce-v1/checkpoint-1024")
HYBRID_ROOT = Path("/mnt/halo/mech-probe/hybrids")
HYBRID_TAIL_LOWER_CE_UPPER = HYBRID_ROOT / "hybrid-kv-tail-upper-ce"
HYBRID_CE_LOWER_TAIL_UPPER = HYBRID_ROOT / "hybrid-kv-ce-upper-tail"
SELECTION_PATH = Path("/workspace/competition/initials/data/mech_probe_seed42_selection.json")
VALIDATION_DIR = Path("/workspace/competition/initials/evaluation/validation")
M1_PANELS = ("val-long-u", "val-everyday-u")
H100_HOURLY_COST_USD = 4.29
HARD_CAP_SECONDS = 25 * 60
INTERNAL_TIME_BUDGET_SECONDS = 23 * 60 + 30
EXPECTED_WALL_SECONDS = 18 * 60
DEFAULT_BATCH_SIZE = 16
ATTENTION_BATCH_SIZE = 4
DECODE_DRAWS = 32
DECODE_SEQUENCE_BATCH = 128
SELECTION_SEED = 42
CE_ADAPTER_SHA256 = {
    "adapter_config.json": "d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410",
    "adapter_model.safetensors": "d78f75ed3253d1b8fdfbf60b618c0459a3cf2a4651288cdd79bfa65460cd828f",
}
ADAPTER_PATHS = {
    "tail": TAIL_ADAPTER,
    "ce": CE_ADAPTER,
    "hybrid_kv_tail_upper_ce": HYBRID_TAIL_LOWER_CE_UPPER,
    "hybrid_kv_ce_upper_tail": HYBRID_CE_LOWER_TAIL_UPPER,
}
FULL_LAYER_TYPE = "full_attention"
SLIDING_LAYER_TYPE = "sliding_attention"
LETTERS = "abcdefghijklmnopqrstuvwxyz"
STOP_FUNC = {
    "i",
    "a",
    "an",
    "the",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "by",
    "from",
    "up",
    "about",
    "into",
    "over",
    "after",
    "and",
    "or",
    "but",
    "so",
    "if",
    "as",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "is",
    "am",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "can",
    "could",
    "should",
    "shall",
    "may",
    "might",
    "must",
    "you",
    "your",
    "me",
    "my",
    "we",
    "our",
    "us",
    "he",
    "him",
    "his",
    "she",
    "her",
    "they",
    "them",
    "their",
    "not",
    "no",
    "yes",
    "just",
    "like",
    "t",
    "s",
    "m",
    "re",
    "ve",
    "ll",
    "d",
    "don",
    "didn",
    "doesn",
    "won",
    "isn",
    "aren",
    "what",
    "when",
    "where",
    "who",
    "why",
    "how",
    "which",
    "there",
    "here",
    "all",
    "some",
    "any",
    "out",
}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


class ProbeDeadlineExceeded(RuntimeError):
    pass


def reject_deadline_passed(started: float, budget_seconds: float = INTERNAL_TIME_BUDGET_SECONDS) -> None:
    if time.monotonic() - started > budget_seconds:
        raise ProbeDeadlineExceeded(f"mechanistic probe exceeded its {budget_seconds}-second internal cap")


def read_jsonl_split(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL with explicit newline splitting; splitlines must not be used on these artifacts."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def _is_digit(char: str) -> bool:
    return unicodedata.category(char) == "Nd"


def _is_letter(char: str) -> bool:
    return unicodedata.category(char).startswith("L")


def _is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _drop_final_punctuation(sentence: str) -> str:
    end = len(sentence.rstrip())
    while end and unicodedata.category(sentence[end - 1]).startswith("P"):
        end -= 1
    return sentence[:end]


def scan_unit_spans(sentence: str) -> list[tuple[str, int, int]]:
    """Return surface units and character spans in the same boundaries as slot_units."""
    text = _drop_final_punctuation(sentence)
    spans: list[tuple[str, int, int]] = []
    index = 0
    apostrophes = {"'", "‘", "’", "ʼ"}
    while index < len(text):
        char = text[index]
        if char.isspace() or char in apostrophes:
            index += 1
            continue
        if _is_digit(char):
            start = index
            end = index + 1
            while end < len(text) and _is_digit(text[end]):
                end += 1
            spans.append((text[start:end], start, end))
            index = end
            continue
        if _is_letter(char):
            letter_start = index
            end = index + 1
            while end < len(text) and text[end] not in apostrophes and (_is_letter(text[end]) or _is_mark(text[end])):
                end += 1
            prefix = text[index - 1] if index > 0 and text[index - 1] in apostrophes else ""
            start = letter_start - 1 if prefix else letter_start
            spans.append((prefix + text[letter_start:end], start, end))
            index = end
            continue
        spans.append((char, index, index + 1))
        index += 1
    return spans


def word_divergence(gold: str, wrong: str) -> tuple[int | None, int]:
    gold_units = slot_units(gold)
    wrong_units = slot_units(wrong)
    shared = min(len(gold_units), len(wrong_units))
    first = None
    differences = abs(len(gold_units) - len(wrong_units))
    for index in range(shared):
        if gold_units[index].casefold() != wrong_units[index].casefold():
            if first is None:
                first = index
            differences += 1
    return first, differences


def invalid_draw_kind(text: str, letters: str) -> str:
    expected = len(letters.split())
    observed = len(slot_units(text))
    if observed < expected:
        return "too_short"
    if observed > expected:
        return "too_long"
    return "wrong_letter"


def pool_absent_kind(target: str, prompt: str, wrong: str) -> tuple[str, int | None]:
    first, _differences = word_divergence(target, wrong)
    if first is None:
        return "no_divergence", None
    gold_units = slot_units(target)
    if first >= len(gold_units):
        return "no_divergence", None
    gold_word = gold_units[first]
    if not gold_word:
        return "open_content_word", first
    folded = gold_word.casefold()
    context_words = set(re.findall(r"[A-Za-z]+", prompt.split("\n\nLetters:")[0].lower()))
    if gold_word[0].isdigit():
        return "number", first
    if gold_word[0].isupper() and first > 0 and folded not in STOP_FUNC and folded not in context_words:
        return "unseen_proper_noun_or_name", first
    if folded in STOP_FUNC:
        return "function_or_contraction", first
    if folded in context_words:
        return "context_word_missed", first
    return "open_content_word", first


def scored_row_details(scored: dict[str, Any], panel_row: dict[str, Any]) -> dict[str, Any]:
    target = str(panel_row["target"])
    ranked = list(scored.get("ranked", []))
    top1 = str(ranked[0].get("text", "")) if ranked else ""
    first, hamming = word_divergence(target, top1) if top1 else (None, 0)
    gold_units = slot_units(target)
    wrong_units = slot_units(top1) if top1 else []
    first_invalid = ""
    first_invalid_kind = ""
    for draw in scored.get("draws", []):
        draw_text = str(draw)
        if not letters_match(draw_text, str(scored["letters"])):
            first_invalid = draw_text
            first_invalid_kind = invalid_draw_kind(draw_text, str(scored["letters"]))
            break
    details = {
        "top1_text": top1,
        "first_divergent_slot": first,
        "first_divergent_gold": gold_units[first] if first is not None and first < len(gold_units) else "",
        "first_divergent_wrong": wrong_units[first] if first is not None and first < len(wrong_units) else "",
        "word_hamming_top1": hamming,
        "first_invalid_draw": first_invalid,
        "first_invalid_kind": first_invalid_kind,
        "target_index": int(scored.get("target_index", -1)),
        "letter_valid_samples": int(scored.get("pool", {}).get("letter_valid_samples", 0)),
        "samples": int(scored.get("pool", {}).get("samples", len(scored.get("draws", [])))),
    }
    if bool(scored.get("scores", {}).get("exact_words@3")):
        category = "hit"
    elif bool(scored.get("pool", {}).get("target_in_pool")):
        category = "in_pool_miss"
    else:
        kind, kind_slot = pool_absent_kind(target, str(panel_row["prompt"]), top1)
        details["pool_absent_kind"] = kind
        if kind_slot is not None:
            details["first_divergent_slot"] = kind_slot
        category = "pool_absent_nonname" if kind not in {"unseen_proper_noun_or_name", "no_divergence"} else "pool_absent_name"
    details["category"] = category
    return details


def stratified_selection(
    scored_by_panel: dict[str, list[dict[str, Any]]],
    panels_by_panel: dict[str, dict[str, dict[str, Any]]],
    seed: int = SELECTION_SEED,
    per_panel_per_category: int = 50,
) -> list[dict[str, Any]]:
    """Choose 100 rows in each outcome stratum, as panel-balanced as the seed-42 outcomes allow."""
    categories = ("hit", "in_pool_miss", "pool_absent_nonname")
    panels = tuple(scored_by_panel)
    rng = random.Random(seed)
    detailed: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for panel, scored_rows in scored_by_panel.items():
        for scored in scored_rows:
            row_id = str(scored["id"])
            if row_id not in panels_by_panel[panel]:
                raise ValueError(f"scored row {row_id} is missing from panel {panel}")
            details = scored_row_details(scored, panels_by_panel[panel][row_id])
            entry = {
                "id": row_id,
                "panel": panel,
                "seed": int(scored.get("seed", seed)),
                "letters": str(scored["letters"]),
                **details,
            }
            detailed[(panel, str(details["category"]))].append(entry)
    selected: list[dict[str, Any]] = []
    selected_ids: set[tuple[str, str]] = set()
    for category in categories:
        category_selected: list[dict[str, Any]] = []
        shortage = 0
        for panel in panels:
            eligible = sorted(detailed.get((panel, category), []), key=lambda row: row["id"])
            take = min(per_panel_per_category, len(eligible))
            chosen = rng.sample(eligible, take) if take < len(eligible) else list(eligible)
            shortage += max(0, per_panel_per_category - take)
            category_selected.extend(chosen)
        if shortage:
            chosen_keys = {(row["panel"], row["id"]) for row in category_selected}
            remainder = sorted(
                (
                    row
                    for panel in panels
                    for row in detailed.get((panel, category), [])
                    if (panel, row["id"]) not in chosen_keys
                ),
                key=lambda row: (row["panel"], row["id"]),
            )
            if len(remainder) < shortage:
                raise ValueError(f"not enough rows for category {category}: short {shortage}, have {len(remainder)}")
            category_selected.extend(rng.sample(remainder, shortage))
        for row in category_selected:
            key = (row["panel"], row["id"])
            if key in selected_ids:
                raise ValueError(f"row selected twice: {key}")
            selected_ids.add(key)
            selected.append({**row, "selection_order": len(selected)})
    counts: dict[str, dict[str, int]] = {category: dict.fromkeys(panels, 0) for category in categories}
    for row in selected:
        counts[row["category"]][row["panel"]] += 1
    for row in selected:
        row["category_panel_counts"] = counts[row["category"]]
    return selected


def selection_manifest(selected: list[dict[str, Any]], source_files: dict[str, str], seed: int = SELECTION_SEED) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in selected:
        counts[row["category"]][row["panel"]] += 1
    return {
        "schema": 1,
        "kind": "mech-probe-seed42-stratified-selection",
        "seed": seed,
        "source_files": {name: {"path": path, "sha256": sha256_file(path)} for name, path in sorted(source_files.items())},
        "category_panel_counts": {category: dict(panels) for category, panels in sorted(counts.items())},
        "rows": selected,
    }


def completion_alignment(tokenizer: Any, completion: str) -> dict[str, Any]:
    """Align alphabetic and digit surface slots with the first tokenizer token overlapping each slot."""
    units = slot_units(completion)
    spans = scan_unit_spans(completion)
    if len(units) != len(spans):
        raise ValueError(f"surface scanner disagree for completion: {len(units)} units vs {len(spans)} spans")
    text = completion + "<turn|>"
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(value) for value in encoded["input_ids"]]
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise ValueError("tokenizer did not return offset mappings; word-slot alignment would be unsafe")
    unit_token_indices: list[int | None] = []
    for unit, start, end in spans:
        if not unit or not (_is_letter(unit[0]) or _is_digit(unit[0]) or unit[0] in "'‘’ʼ"):
            unit_token_indices.append(None)
            continue
        char = start
        token_index = None
        for index, offset in enumerate(offsets):
            if offset is None:
                continue
            token_start, token_end = int(offset[0]), int(offset[1])
            if token_start <= char < token_end or (token_start < end and start < token_end):
                token_index = index
                break
        if token_index is None:
            raise ValueError(f"no token overlaps completion unit {unit!r} at character {start}")
        unit_token_indices.append(token_index)
    return {"ids": ids, "offsets": offsets, "units": units, "unit_token_indices": unit_token_indices}


def rendered_prompt(tokenizer: Any, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def prompt_layout(tokenizer: Any, prompt: str, letters: str) -> dict[str, Any]:
    rendered = rendered_prompt(tokenizer, prompt)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(value) for value in encoded["input_ids"]]
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise ValueError("tokenizer did not return prompt offset mappings")
    marker = "\nLetters: "
    marker_index = rendered.rfind(marker)
    if marker_index < 0:
        raise ValueError("rendered prompt has no Letters line")
    letters_start = marker_index + len(marker)
    letters_end = letters_start + len(letters)
    if rendered[letters_start:letters_end] != letters:
        raise ValueError("letters string is not contiguous in the rendered prompt")
    positions = []
    for match in re.finditer(r"\S+", rendered[letters_start:letters_end]):
        char = letters_start + (match.start() + match.end() - 1) // 2
        token_index = None
        for index, offset in enumerate(offsets):
            if offset is None:
                continue
            start, end = int(offset[0]), int(offset[1])
            if start <= char < end:
                token_index = index
                break
        if token_index is None:
            raise ValueError("no prompt token overlaps a typed letter")
        positions.append(token_index)
    if len(positions) != len(letters.split()):
        raise ValueError(f"typed-letter alignment count mismatch: {len(positions)} vs {len(letters.split())}")
    history_end = positions[0] if positions else 0
    return {"ids": ids, "offsets": offsets, "letter_token_positions": positions, "history_end": history_end}


def two_letter_hint_letters(target: str, letters: str) -> str:
    symbols = letters.split()
    units = slot_units(target)
    if len(symbols) != len(units):
        raise ValueError(f"letters and target units differ: {len(symbols)} vs {len(units)}")
    hinted = []
    for symbol, unit in zip(symbols, units, strict=True):
        if unit and _is_letter(unit[0]):
            letters_only = "".join(char for char in unit if _is_letter(char) or _is_mark(char))
            hinted.append(letters_only[:2].lower() if len(letters_only) >= 2 else symbol)
        else:
            hinted.append(symbol)
    return " ".join(hinted)


def hidden_state_for_layer(hidden_states: Any, layer: int, num_layers: int) -> torch.Tensor:
    if len(hidden_states) == num_layers:
        return hidden_states[layer]
    if len(hidden_states) == num_layers + 1:
        return hidden_states[layer + 1]
    raise ValueError(f"hidden state count {len(hidden_states)} matches neither {num_layers} nor {num_layers + 1}")


def recorded_layer_output(outputs: Any, layer: int, num_layers: int) -> torch.Tensor:
    if len(outputs) == num_layers:
        return outputs[layer]
    if len(outputs) == num_layers + 1:
        return outputs[layer + 1]
    raise ValueError(f"recorded output count {len(outputs)} matches neither {num_layers} nor {num_layers + 1}")


def exact_softcap_readout(hidden: torch.Tensor, norm: Any, lm_head: Any, softcap: float) -> torch.Tensor:
    logits = lm_head(norm(hidden))
    logits = logits / softcap
    logits = torch.tanh(logits)
    return logits * softcap


def text_config_of(config: Any) -> Any:
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        return get_text_config()
    return getattr(config, "text_config", config)


def model_text_config(model: Any) -> Any:
    return text_config_of(model.config)


def unwrap_conditional_model(model: Any) -> Any:
    candidates = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        candidates.append(get_base())
    for attr in ("base_model", "model"):
        value = getattr(model, attr, None)
        if value is not None:
            candidates.append(value)
    for candidate in list(candidates):
        inner = getattr(candidate, "model", None)
        if inner is not None:
            candidates.append(inner)
    for candidate in candidates:
        if hasattr(candidate, "lm_head") and hasattr(candidate, "model") and hasattr(candidate.model, "language_model"):
            return candidate
        if hasattr(candidate, "lm_head") and hasattr(candidate, "language_model"):
            return candidate
    raise ValueError("could not find the conditional language model and lm_head on the loaded model")


def readout_modules(model: Any) -> tuple[Any, Any]:
    root = unwrap_conditional_model(model)
    if hasattr(root, "model") and hasattr(root.model, "language_model"):
        language = root.model.language_model
    else:
        language = root.language_model
    norm = getattr(language, "norm", None)
    if norm is None:
        raise ValueError("language model has no final norm")
    return norm, root.lm_head


def build_letter_masks(tokenizer: Any, vocab_size: int, device: torch.device) -> torch.Tensor:
    tokens = tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
    matrix = torch.zeros((vocab_size, len(LETTERS)), dtype=torch.float32)
    for token_id, token in enumerate(tokens):
        text = str(token).replace("▁", " ").replace("Ġ", " ").lstrip()
        while text and text[0] in "'‘’ʼ":
            text = text[1:]
        if not text or not _is_letter(text[0]):
            continue
        letter = text[0].casefold()
        if letter in LETTERS:
            matrix[token_id, LETTERS.index(letter)] = 1.0
    return matrix.to(device)



def attention_setter(model: Any) -> Any:
    direct = getattr(model, "set_attn_implementation", None)
    if callable(direct):
        return direct
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        return getattr(get_base(), "set_attn_implementation", None)
    return None

def adapter_context(model: Any, adapter: str):
    if adapter == "base":
        disable = getattr(model, "disable_adapter", None)
        return disable() if callable(disable) else nullcontext()
    set_adapter = getattr(model, "set_adapter", None)
    if not callable(set_adapter):
        raise ValueError("model does not support adapter switching")
    set_adapter(adapter)
    return nullcontext()



def require_document_keys(document: dict[str, Any], required: set[str], name: str) -> None:
    missing = sorted(required - set(document))
    if missing:
        raise ValueError(f"{name} is missing required keys: {missing}")


def validate_m1_document(document: dict[str, Any]) -> None:
    require_document_keys(
        document,
        {"schema", "experiment", "base_model", "revision", "adapters", "readout", "selection", "runtime", "decision_inputs", "aggregates", "first_divergent_records"},
        "m1 document",
    )
    if document["schema"] != 1:
        raise ValueError("m1 document schema must be 1")
    require_document_keys(document["readout"], {"final_norm", "lm_head", "softcap", "formula"}, "m1 readout")
    require_document_keys(document["decision_inputs"], {"m1a", "m1b"}, "m1 decision inputs")
    if not isinstance(document["aggregates"], list) or not isinstance(document["first_divergent_records"], list):
        raise ValueError("m1 aggregates and first_divergent_records must be lists")


def validate_m2_document(document: dict[str, Any]) -> None:
    require_document_keys(
        document,
        {"schema", "experiment", "base_model", "revision", "attention", "selection", "runtime", "decision_inputs", "aggregates"},
        "m2 document",
    )
    if document["schema"] != 1:
        raise ValueError("m2 document schema must be 1")
    require_document_keys(document["attention"], {"implementation", "layers", "first_kv_shared_layer"}, "m2 attention")
    require_document_keys(document["decision_inputs"], {"m2b_attention_drift"}, "m2 decision inputs")


def validate_m2b_document(document: dict[str, Any]) -> None:
    require_document_keys(
        document,
        {"schema", "experiment", "base_model", "revision", "decode", "selection", "runtime", "decision_inputs", "summaries", "rows"},
        "m2b document",
    )
    if document["schema"] != 1:
        raise ValueError("m2b document schema must be 1")
    require_document_keys(document["decode"], {"draws", "filter", "ranking", "implementation"}, "m2b decode")
    require_document_keys(document["decision_inputs"], {"m2a_kv_boundary"}, "m2b decision inputs")


def validate_probe_summary(document: dict[str, Any]) -> None:
    require_document_keys(
        document,
        {"schema", "experiment", "status", "artifacts", "adapter_sha256", "decision_inputs", "decision_rules", "time", "cost"},
        "probe summary",
    )
    if document["schema"] != 1:
        raise ValueError("probe summary schema must be 1")
    require_document_keys(document["artifacts"], {"m1", "m2_attention", "m2b_layer_swap"}, "probe artifacts")
    require_document_keys(document["decision_rules"], {"m1a_fires", "m1b_fires", "m2a_fires", "m2b_fires"}, "probe decision rules")
    require_document_keys(document["cost"], {"h100_hourly_usd", "actual_at_wall_time_usd", "expected_usd_estimate", "hard_cap_usd"}, "probe cost")

def median_or_none(values: list[float]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(median(finite)) if finite else None


def lens_measurement_rows(
    hidden_states: Any,
    positions: list[dict[str, Any]],
    norm: Any,
    lm_head: Any,
    softcap: float,
    letter_matrix: torch.Tensor,
    num_layers: int,
    chunk_size: int = 256,
) -> list[dict[str, Any]]:
    """Project selected positions through the exact final readout, layer by layer."""
    if not positions:
        return []
    device = letter_matrix.device
    batch_index = torch.tensor([int(row["batch_index"]) for row in positions], device=device, dtype=torch.long)
    sequence_index = torch.tensor([int(row["prediction_position"]) for row in positions], device=device, dtype=torch.long)
    gold_ids = torch.tensor([int(row["gold_token_id"]) for row in positions], device=device, dtype=torch.long)
    wrong_ids = torch.tensor([int(row["wrong_token_id"]) for row in positions], device=device, dtype=torch.long)
    letter_ids = torch.tensor([int(row["letter_index"]) for row in positions], device=device, dtype=torch.long)
    measurements = []
    for layer in range(num_layers):
        hidden = hidden_state_for_layer(hidden_states, layer, num_layers)
        selected = hidden[batch_index, sequence_index]
        for start in range(0, len(positions), chunk_size):
            end = min(len(positions), start + chunk_size)
            logits = exact_softcap_readout(selected[start:end], norm, lm_head, softcap)
            float_logits = logits.float()
            logprobs = torch.log_softmax(float_logits, dim=-1)
            chunk_gold = gold_ids[start:end]
            gold_logit = float_logits.gather(1, chunk_gold[:, None]).squeeze(1)
            gold_lp = logprobs.gather(1, chunk_gold[:, None]).squeeze(1)
            ranks = (float_logits > gold_logit[:, None]).sum(dim=1) + 1
            masked = float_logits.clone()
            masked.scatter_(1, chunk_gold[:, None], torch.finfo(masked.dtype).min)
            rival_lp, rival_token = torch.max(torch.log_softmax(masked, dim=-1), dim=1)
            probs = torch.exp(logprobs)
            letter_probs = probs @ letter_matrix
            valid_mass = letter_probs.gather(1, letter_ids[start:end][:, None]).squeeze(1)
            entropy = (-(probs * logprobs).sum(dim=1) / math.log(2.0)).cpu().tolist()
            chunk_wrong = wrong_ids[start:end]
            wrong_lp_values: list[float | None] = []
            for local_index, token_id in enumerate(chunk_wrong.cpu().tolist()):
                wrong_lp_values.append(float(logprobs[local_index, token_id].item()) if token_id >= 0 else None)
            rows = {
                "gold_rank": [int(value) for value in ranks.cpu().tolist()],
                "gold_logprob": [float(value) for value in gold_lp.cpu().tolist()],
                "rival_token": [int(value) for value in rival_token.cpu().tolist()],
                "rival_logprob": [float(value) for value in rival_lp.cpu().tolist()],
                "wrong_completion_logprob": wrong_lp_values,
                "letter_valid_mass": [float(value) for value in valid_mass.cpu().tolist()],
                "entropy_bits": [float(value) for value in entropy],
            }
            for local_index in range(end - start):
                position = positions[start + local_index]
                measurement = {
                    "layer": layer,
                    "row_index": int(position["row_index"]),
                    "slot": int(position["slot"]),
                    "is_first_divergent": bool(position["is_first_divergent"]),
                    "pass_kind": str(position["pass_kind"]),
                    "gold_rank": rows["gold_rank"][local_index],
                    "gold_logprob": rows["gold_logprob"][local_index],
                    "rival_token": rows["rival_token"][local_index],
                    "rival_logprob": rows["rival_logprob"][local_index],
                    "gold_minus_rival": rows["gold_logprob"][local_index] - rows["rival_logprob"][local_index],
                    "letter_valid_mass": rows["letter_valid_mass"][local_index],
                    "entropy_bits": rows["entropy_bits"][local_index],
                }
                wrong_lp = rows["wrong_completion_logprob"][local_index]
                if wrong_lp is not None:
                    measurement["wrong_completion_logprob"] = wrong_lp
                    measurement["gold_minus_wrong_completion"] = rows["gold_logprob"][local_index] - wrong_lp
                measurements.append(measurement)
    return measurements


def paired_hint_kl_rows(
    gold_hidden_states: Any,
    hint_hidden_states: Any,
    gold_positions: list[dict[str, Any]],
    hint_positions: list[dict[str, Any]],
    norm: Any,
    lm_head: Any,
    softcap: float,
    device: torch.device,
    num_layers: int,
    chunk_size: int = 128,
) -> list[dict[str, Any]]:
    """Compute exact full-vocabulary KL(q_hint || p_base) at paired first-divergent positions."""
    gold_by_key = {(int(row["row_index"]), int(row["slot"])): row for row in gold_positions}
    pairs = []
    for hint in hint_positions:
        key = (int(hint["row_index"]), int(hint["slot"]))
        gold = gold_by_key.get(key)
        if gold is not None:
            pairs.append((gold, hint))
    if not pairs:
        return []
    gold_batch = torch.tensor([int(gold["batch_index"]) for gold, _hint in pairs], device=device, dtype=torch.long)
    gold_sequence = torch.tensor([int(gold["prediction_position"]) for gold, _hint in pairs], device=device, dtype=torch.long)
    hint_batch = torch.tensor([int(hint["batch_index"]) for _gold, hint in pairs], device=device, dtype=torch.long)
    hint_sequence = torch.tensor([int(hint["prediction_position"]) for _gold, hint in pairs], device=device, dtype=torch.long)
    rows = []
    for layer in range(num_layers):
        gold_hidden = hidden_state_for_layer(gold_hidden_states, layer, num_layers)
        hint_hidden = hidden_state_for_layer(hint_hidden_states, layer, num_layers)
        gold_selected = gold_hidden[gold_batch, gold_sequence]
        hint_selected = hint_hidden[hint_batch, hint_sequence]
        for start in range(0, len(pairs), chunk_size):
            end = min(len(pairs), start + chunk_size)
            base_logits = exact_softcap_readout(gold_selected[start:end], norm, lm_head, softcap).float()
            hint_logits = exact_softcap_readout(hint_selected[start:end], norm, lm_head, softcap).float()
            base_logprobs = torch.log_softmax(base_logits, dim=-1)
            hint_logprobs = torch.log_softmax(hint_logits, dim=-1)
            hint_probs = torch.exp(hint_logprobs)
            kl_nats = (hint_probs * (hint_logprobs - base_logprobs)).sum(dim=1).cpu().tolist()
            for local_index, kl_natural in enumerate(kl_nats):
                _gold, hint = pairs[start + local_index]
                rows.append(
                    {
                        "layer": layer,
                        "row_index": int(hint["row_index"]),
                        "slot": int(hint["slot"]),
                        "pass_kind": "hint",
                        "is_first_divergent": True,
                        "kl_divergence_nats": float(kl_natural),
                        "kl_divergence_bits": float(kl_natural / math.log(2.0)),
                    }
                )
    return rows


def pad_batch(
    sequences: list[list[int]], pad_token_id: int, device: torch.device, *, left: bool = False
) -> dict[str, torch.Tensor]:
    width = max(len(sequence) for sequence in sequences)
    input_ids = torch.full((len(sequences), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        if left:
            input_ids[row, width - len(sequence) :] = torch.tensor(sequence, dtype=torch.long)
            attention_mask[row, width - len(sequence) :] = 1
        else:
            input_ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            attention_mask[row, : len(sequence)] = 1
    return {"input_ids": input_ids.to(device), "attention_mask": attention_mask.to(device)}


def build_runtime_rows(tokenizer: Any, selected: list[dict[str, Any]], panel_rows: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    runtime = []
    for index, entry in enumerate(selected):
        panel_row = panel_rows[entry["panel"]][entry["id"]]
        target = str(panel_row["target"])
        prompt = str(panel_row["prompt"])
        gold = completion_alignment(tokenizer, target)
        wrong_text = str(entry.get("top1_text", ""))
        wrong = completion_alignment(tokenizer, wrong_text) if wrong_text else None
        hint_letters = two_letter_hint_letters(target, str(entry["letters"]))
        hint_prompt = replace_prompt_letters(prompt, hint_letters)
        runtime.append(
            {
                "row_index": index,
                "id": entry["id"],
                "panel": entry["panel"],
                "category": entry["category"],
                "letters": str(entry["letters"]),
                "target": target,
                "prompt": prompt,
                "prompt_ids": prompt_ids(tokenizer, prompt),
                "hint_prompt_ids": prompt_ids(tokenizer, hint_prompt),
                "gold": gold,
                "wrong_text": wrong_text,
                "wrong": wrong,
                "word_hamming_top1": int(entry.get("word_hamming_top1", 0)),
                "first_divergent_slot": entry.get("first_divergent_slot"),
                "first_invalid_draw": str(entry.get("first_invalid_draw", "")),
                "first_invalid_kind": str(entry.get("first_invalid_kind", "")),
                "top1_text": wrong_text,
            }
        )
    return runtime


def lens_positions_for_rows(rows: list[dict[str, Any]], pass_kind: str, batch_indexes: dict[int, int]) -> list[dict[str, Any]]:
    positions = []
    for row in rows:
        prompt_length = len(row["hint_prompt_ids"] if pass_kind == "hint" else row["prompt_ids"])
        source = row["wrong"] if pass_kind == "wrong" else row["gold"]
        if source is None:
            continue
        divergent = row.get("first_divergent_slot")
        if pass_kind in {"wrong", "hint"} and divergent is None:
            continue
        for slot, gold_token_index in enumerate(row["gold"]["unit_token_indices"]):
            if pass_kind == "hint" and slot != divergent:
                continue
            if pass_kind == "wrong" and slot != divergent:
                continue
            token_index = gold_token_index
            if pass_kind == "wrong":
                if slot >= len(row["wrong"]["unit_token_indices"]):
                    continue
                token_index = row["wrong"]["unit_token_indices"][slot]
            if token_index is None or gold_token_index is None:
                continue
            gold_token_id = int(row["gold"]["ids"][gold_token_index])
            wrong_token_id = -1
            if slot == divergent and row["wrong"] is not None:
                wrong_index = row["wrong"]["unit_token_indices"][slot] if slot < len(row["wrong"]["unit_token_indices"]) else None
                if wrong_index is not None:
                    wrong_token_id = int(row["wrong"]["ids"][wrong_index])
            symbols = row["letters"].split()
            if slot >= len(symbols):
                continue
            letter = symbols[slot][0].casefold() if symbols[slot] else ""
            if letter not in LETTERS:
                continue
            positions.append(
                {
                    "batch_index": batch_indexes[int(row["row_index"])],
                    "row_index": int(row["row_index"]),
                    "slot": slot,
                    "pass_kind": pass_kind,
                    "prediction_position": prompt_length + int(token_index) - 1,
                    "gold_token_id": gold_token_id,
                    "wrong_token_id": wrong_token_id,
                    "letter_index": LETTERS.index(letter),
                    "is_first_divergent": slot == divergent,
                }
            )
    return positions


def summarize_lens_measurements(measurements: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    row_by_index = {int(row["row_index"]): row for row in rows}
    fields = (
        "gold_rank",
        "gold_logprob",
        "rival_logprob",
        "gold_minus_rival",
        "wrong_completion_logprob",
        "gold_minus_wrong_completion",
        "letter_valid_mass",
        "entropy_bits",
    )
    for measurement in measurements:
        row = row_by_index[int(measurement["row_index"])]
        scope = "first_divergent" if measurement["is_first_divergent"] else "all_word_initial"
        for key_scope in {scope, "all_word_initial"}:
            key = (
                measurement["pass_kind"],
                row["panel"],
                row["category"],
                key_scope,
                int(measurement["layer"]),
            )
            grouped[key].append(measurement)
    summaries = []
    for (pass_kind, panel, category, scope, layer), values in sorted(grouped.items()):
        row: dict[str, Any] = {
            "pass_kind": pass_kind,
            "panel": panel,
            "category": category,
            "scope": scope,
            "layer": layer,
            "count": len(values),
        }
        for field in fields:
            row[field + "_median"] = median_or_none([value.get(field) for value in values])
        summaries.append(row)
    return summaries


def first_divergent_records(measurements: list[dict[str, Any]], rows: list[dict[str, Any]], adapter: str) -> list[dict[str, Any]]:
    row_by_index = {int(row["row_index"]): row for row in rows}
    records = []
    for measurement in measurements:
        if not measurement["is_first_divergent"]:
            continue
        row = row_by_index[int(measurement["row_index"])]
        record = {
            "adapter": adapter,
            "id": row["id"],
            "panel": row["panel"],
            "category": row["category"],
            "word_hamming_top1": int(row["word_hamming_top1"]),
            **{key: value for key, value in measurement.items() if key not in {"row_index"}},
        }
        records.append(record)
    return records


def m1_decision_inputs(
    records: list[dict[str, Any]], num_layers: int, hint_kl_records: list[dict[str, Any]]
) -> dict[str, Any]:
    def values(adapter: str, pass_kind: str, predicate, field: str, layers: range | list[int]) -> list[float]:
        return [
            float(row[field])
            for row in records
            if row["adapter"] == adapter
            and row["pass_kind"] == pass_kind
            and int(row["layer"]) in layers
            and predicate(row)
            and row.get(field) is not None
        ]

    def ranking_rows(row: dict[str, Any]) -> bool:
        return row["category"] != "hit" and (row["category"] == "in_pool_miss" or int(row.get("word_hamming_top1", 99)) == 1)

    def pool_absent(row: dict[str, Any]) -> bool:
        return row["category"] == "pool_absent_nonname"

    early = values("tail", "gold", ranking_rows, "gold_rank", range(15, 29))
    late = values("tail", "gold", ranking_rows, "gold_rank", range(29, 35))
    mid_layer_medians = [
        median_or_none(values("tail", "gold", ranking_rows, "gold_rank", [layer])) for layer in range(15, 29)
    ]
    late_layer_medians = [
        median_or_none(values("tail", "gold", ranking_rows, "gold_rank", [layer])) for layer in range(29, 35)
    ]
    finite_mid_layers = [value for value in mid_layer_medians if value is not None]
    finite_late_layers = [value for value in late_layer_medians if value is not None]
    best_mid_layer_median = min(finite_mid_layers) if finite_mid_layers else None
    late_layer_median = median_or_none(finite_late_layers)
    late_minus_best_mid = (
        late_layer_median - best_mid_layer_median if late_layer_median is not None and best_mid_layer_median is not None else None
    )

    layer_medians = []
    for layer in range(num_layers):
        layer_medians.append(median_or_none(values("tail", "gold", pool_absent, "gold_rank", [layer])))

    final_layer = num_layers - 1
    delta_rows = []
    entropy_values = []
    base_gold: dict[str, dict[str, Any]] = {}
    hint_gold: dict[str, dict[str, Any]] = {}
    for row in records:
        if int(row["layer"]) != final_layer:
            continue
        if row["adapter"] == "tail" and row["pass_kind"] == "gold" and row["category"] == "pool_absent_nonname":
            base_gold[row["id"]] = row
        if row["adapter"] == "tail" and row["pass_kind"] == "hint" and row["category"] == "pool_absent_nonname":
            hint_gold[row["id"]] = row
    for row_id, hint in hint_gold.items():
        base = base_gold.get(row_id)
        if base is not None:
            delta_rows.append(float(hint["gold_logprob"]) - float(base["gold_logprob"]))
            entropy_values.append(float(hint["entropy_bits"]))
    finite_layer_medians = [value for value in layer_medians if value is not None]
    kl_layer_medians = []
    for layer in range(num_layers):
        kl_layer_medians.append(
            median_or_none(
                [
                    float(row["kl_divergence_nats"])
                    for row in hint_kl_records
                    if row["adapter"] == "tail" and row["category"] == "pool_absent_nonname" and int(row["layer"]) == layer
                ]
            )
        )
    result = {
        "m1a": {
            "rows_rule": "tail in-pool misses plus one-word-off misses, first divergent slot",
            "gold_rank_median_l15_28": median_or_none(early),
            "gold_rank_median_l29_34": median_or_none(late),
            "layer_median_gold_ranks_l15_28": mid_layer_medians,
            "layer_median_gold_ranks_l29_34": late_layer_medians,
            "best_layer_median_gold_rank_l15_28": best_mid_layer_median,
            "median_layer_median_gold_rank_l29_34": late_layer_median,
            "late_minus_mid_rank": late_minus_best_mid,
            "measurements_l15_28": len(early),
            "measurements_l29_34": len(late),
        },
        "m1b": {
            "rows_rule": "tail non-name pool-absent misses, first divergent slot; probability and entropy use the final layer",
            "final_layer": final_layer,
            "minimum_layer_median_gold_rank": min(finite_layer_medians) if finite_layer_medians else None,
            "layer_median_gold_ranks": layer_medians,
            "hint_minus_base_logprob_median": median_or_none(delta_rows),
            "hint_probability_ratio_at_median_delta": math.exp(median_or_none(delta_rows) or 0.0) if delta_rows else None,
            "hint_entropy_bits_median": median_or_none(entropy_values),
            "hint_kl_nats_layer_medians": kl_layer_medians,
            "hint_kl_nats_final_layer_median": kl_layer_medians[final_layer] if kl_layer_medians else None,
            "paired_hint_measurements": len(delta_rows),
        },
    }
    result["m1a"]["fires"] = bool(
        result["m1a"]["best_layer_median_gold_rank_l15_28"] is not None
        and result["m1a"]["best_layer_median_gold_rank_l15_28"] <= 5
        and result["m1a"]["late_minus_mid_rank"] is not None
        and result["m1a"]["late_minus_mid_rank"] > 0
    )
    result["m1b"]["fires"] = bool(
        result["m1b"]["minimum_layer_median_gold_rank"] is not None
        and result["m1b"]["minimum_layer_median_gold_rank"] > 20
        and result["m1b"]["hint_minus_base_logprob_median"] is not None
        and result["m1b"]["hint_minus_base_logprob_median"] >= 1.1
        and result["m1b"]["hint_entropy_bits_median"] is not None
        and result["m1b"]["hint_entropy_bits_median"] > 0.5
    )
    return result


def run_m1(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    letter_matrix: torch.Tensor,
    device: torch.device,
    output_dir: Path,
    started: float,
    batch_size: int,
    smoke: bool = False,
) -> dict[str, Any]:
    del tokenizer
    text_config = model_text_config(model)
    num_layers = int(text_config.num_hidden_layers)
    softcap = getattr(text_config, "final_logit_softcapping", None)
    if softcap is None or not math.isfinite(float(softcap)):
        raise ValueError("model text config has no finite final_logit_softcapping")
    norm, lm_head = readout_modules(model)
    pad_token_id = int(getattr(text_config, "pad_token_id", 0) or 0)
    adapters = ("base", "tail", "ce")
    all_measurements: list[dict[str, Any]] = []
    first_records: list[dict[str, Any]] = []
    hint_kl_records: list[dict[str, Any]] = []
    passes_started = time.monotonic()
    forward_count = 0
    for adapter in adapters:
        for pass_kind in ("gold", "wrong", "hint"):
            if adapter == "tail" and pass_kind == "hint":
                continue
            pair_hint = adapter == "tail" and pass_kind == "gold"
            if pass_kind == "wrong":
                pass_rows = [row for row in rows if row["category"] != "hit" and row["wrong"] is not None]
            elif pass_kind == "hint":
                if adapter != "tail":
                    continue
                pass_rows = [row for row in rows if row["category"] != "hit"]
            else:
                pass_rows = list(rows)
            if smoke:
                pass_rows = pass_rows[:2]
            if not pass_rows:
                continue
            for start in range(0, len(pass_rows), batch_size):
                reject_deadline_passed(started)
                batch_rows = pass_rows[start : start + batch_size]
                sequences = []
                for row in batch_rows:
                    completion_info = row["wrong"] if pass_kind == "wrong" else row["gold"]
                    sequences.append(list(row["prompt_ids"]) + list(completion_info["ids"]))
                batch_indexes = {int(row["row_index"]): index for index, row in enumerate(batch_rows)}
                positions = lens_positions_for_rows(batch_rows, pass_kind, batch_indexes)
                if not positions:
                    continue
                encoded = pad_batch(sequences, pad_token_id, device)
                with adapter_context(model, adapter), torch.inference_mode():
                    output = model(
                        **encoded,
                        output_hidden_states=True,
                        tie_last_hidden_states=False,
                        use_cache=False,
                    )
                forward_count += len(batch_rows)
                measurements = lens_measurement_rows(
                    output.hidden_states,
                    positions,
                    norm,
                    lm_head,
                    float(softcap),
                    letter_matrix,
                    num_layers,
                )
                for measurement in measurements:
                    measurement["adapter"] = adapter
                all_measurements.extend(measurements)
                first_records.extend(first_divergent_records(measurements, batch_rows, adapter))

                hint_output = None
                hint_positions = []
                if pair_hint:
                    hint_rows = [row for row in batch_rows if row["category"] != "hit"]
                    if hint_rows:
                        hint_sequences = [list(row["hint_prompt_ids"]) + list(row["gold"]["ids"]) for row in hint_rows]
                        hint_batch_indexes = {int(row["row_index"]): index for index, row in enumerate(hint_rows)}
                        hint_positions = lens_positions_for_rows(hint_rows, "hint", hint_batch_indexes)
                        if hint_positions:
                            hint_encoded = pad_batch(hint_sequences, pad_token_id, device)
                            with adapter_context(model, adapter), torch.inference_mode():
                                hint_output = model(
                                    **hint_encoded,
                                    output_hidden_states=True,
                                    tie_last_hidden_states=False,
                                    use_cache=False,
                                )
                            forward_count += len(hint_rows)
                            hint_measurements = lens_measurement_rows(
                                hint_output.hidden_states,
                                hint_positions,
                                norm,
                                lm_head,
                                float(softcap),
                                letter_matrix,
                                num_layers,
                            )
                            for measurement in hint_measurements:
                                measurement["adapter"] = adapter
                            all_measurements.extend(hint_measurements)
                            first_records.extend(first_divergent_records(hint_measurements, hint_rows, adapter))
                            kl_rows = paired_hint_kl_rows(
                                output.hidden_states,
                                hint_output.hidden_states,
                                positions,
                                hint_positions,
                                norm,
                                lm_head,
                                float(softcap),
                                device,
                                num_layers,
                            )
                            row_by_index = {int(row["row_index"]): row for row in hint_rows}
                            for kl_row in kl_rows:
                                source_row = row_by_index[int(kl_row["row_index"])]
                                kl_row.update(
                                    {
                                        "adapter": adapter,
                                        "id": source_row["id"],
                                        "panel": source_row["panel"],
                                        "category": source_row["category"],
                                    }
                                )
                            hint_kl_records.extend(kl_rows)
                            del hint_measurements, kl_rows
                del output, measurements
                if hint_output is not None:
                    del hint_output
    aggregates = summarize_lens_measurements(all_measurements, rows)
    decisions = m1_decision_inputs(first_records, num_layers, hint_kl_records)
    document = {
        "schema": 1,
        "experiment": "M1 exact-softcap per-layer logit lens",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "adapters": list(adapters),
        "readout": {
            "hidden_state_indexing": "recorded decoder-layer outputs; if embeddings are present, index layer+1; final state is untied so the final norm is applied exactly once",
            "final_norm": "model language_model.norm",
            "lm_head": "model lm_head",
            "softcap": float(softcap),
            "formula": "softcap * tanh(lm_head(norm(hidden)) / softcap)",
        },
        "selection": {"rows": len(rows), "seed": SELECTION_SEED},
        "runtime": {
            "forward_rows": forward_count,
            "wall_seconds": time.monotonic() - passes_started,
            "batch_size": batch_size,
            "privileged_hint_adapters": ["tail"],
            "privileged_hint_rows": "all selected miss rows; decision rule uses non-name pool-absent misses",
        },
        "decision_inputs": decisions,
        "aggregates": aggregates,
        "first_divergent_records": first_records,
        "hint_kl_records": hint_kl_records,
    }
    validate_m1_document(document)
    write_json(output_dir / "m1-logit-lens.json", document)
    return document


def select_attention_rows(rows: list[dict[str, Any]], seed: int = SELECTION_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed + 1)
    selected = []
    for panel in M1_PANELS:
        panel_rows = [row for row in rows if row["panel"] == panel]
        for category in ("hit", "in_pool_miss", "pool_absent_nonname"):
            eligible = sorted((row for row in panel_rows if row["category"] == category), key=lambda row: row["id"])
            take = min(10, len(eligible))
            selected.extend(rng.sample(eligible, take) if take < len(eligible) else list(eligible))
    return selected


def completion_for_attention(row: dict[str, Any]) -> tuple[str, bool, str]:
    if row["category"] == "hit":
        return str(row["top1_text"]), True, "hit_top1_valid"
    if row.get("first_invalid_draw"):
        return str(row["first_invalid_draw"]), False, str(row.get("first_invalid_kind", "letter_invalid"))
    return str(row["top1_text"]), True, "top1_valid"


def attention_measurements(
    attentions: Any,
    batch_rows: list[dict[str, Any]],
    alignments: list[dict[str, Any]],
    num_layers: int,
    attention_layers: list[int],
) -> list[dict[str, Any]]:
    measurements = []
    for batch_index, (row, alignment) in enumerate(zip(batch_rows, alignments, strict=True)):
        prompt_length = len(row["prompt_ids"])
        letter_positions = row["prompt_layout"]["letter_token_positions"]
        history_end = int(row["prompt_layout"]["history_end"])
        completion = alignment["completion"]
        for slot, token_index in enumerate(completion["unit_token_indices"]):
            if token_index is None or slot >= len(letter_positions):
                continue
            query_position = prompt_length + int(token_index)
            for layer in attention_layers:
                attention = recorded_layer_output(attentions, layer, num_layers)[batch_index]
                weights = attention[:, query_position, :].mean(dim=0).float()
                exact = float(weights[letter_positions[slot]].item())
                adjacent = 0.0
                for neighbor in (slot - 1, slot + 1):
                    if 0 <= neighbor < len(letter_positions):
                        adjacent += float(weights[letter_positions[neighbor]].item())
                history = float(weights[:history_end].sum().item())
                prior_end = query_position
                prior_output = float(weights[prompt_length:prior_end].sum().item()) if prior_end > prompt_length else 0.0
                accounted = exact + adjacent + history + prior_output
                measurements.append(
                    {
                        "row_index": int(row["row_index"]),
                        "id": row["id"],
                        "panel": row["panel"],
                        "category": row["category"],
                        "completion_valid": bool(alignment["completion_valid"]),
                        "completion_kind": alignment["completion_kind"],
                        "exact_hit": row["category"] == "hit",
                        "slot": slot,
                        "layer": layer,
                        "exact_letter_mass": exact,
                        "adjacent_letter_mass": adjacent,
                        "history_mass": history,
                        "prior_output_mass": prior_output,
                        "other_mass": max(0.0, float(weights.sum().item()) - accounted),
                    }
                )
    return measurements


def summarize_attention(measurements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for measurement in measurements:
        key = (
            measurement["adapter"],
            int(measurement["layer"]),
            measurement["panel"],
            bool(measurement["completion_valid"]),
            bool(measurement["exact_hit"]),
        )
        grouped[key].append(measurement)
    rows = []
    for (adapter, layer, panel, completion_valid, exact_hit), values in sorted(grouped.items()):
        rows.append(
            {
                "adapter": adapter,
                "layer": layer,
                "panel": panel,
                "completion_valid": completion_valid,
                "exact_hit": exact_hit,
                "count": len(values),
                "exact_letter_mass_median": median_or_none([row["exact_letter_mass"] for row in values]),
                "adjacent_letter_mass_median": median_or_none([row["adjacent_letter_mass"] for row in values]),
                "history_mass_median": median_or_none([row["history_mass"] for row in values]),
                "prior_output_mass_median": median_or_none([row["prior_output_mass"] for row in values]),
                "other_mass_median": median_or_none([row["other_mass"] for row in values]),
            }
        )
    return rows


def m2_decision_inputs(measurements: list[dict[str, Any]]) -> dict[str, Any]:
    def values(adapter: str, layer: int, field: str) -> list[float]:
        return [
            float(row[field])
            for row in measurements
            if row["adapter"] == adapter and int(row["layer"]) == layer and row.get(field) is not None
        ]

    def exact(adapter: str, layer: int) -> float | None:
        return median_or_none(values(adapter, layer, "exact_letter_mass"))

    def adjacent(adapter: str, layer: int) -> float | None:
        return median_or_none(values(adapter, layer, "adjacent_letter_mass"))

    tail_exact = [exact("tail", layer) for layer in (9, 14)]
    ce_exact = [exact("ce", layer) for layer in (9, 14)]
    tail_adjacent = [adjacent("tail", layer) for layer in (9, 14)]
    ce_adjacent = [adjacent("ce", layer) for layer in (9, 14)]
    losses = []
    shifts = []
    for tail, ce in zip(tail_exact, ce_exact, strict=True):
        if tail and ce is not None and tail > 0:
            losses.append((tail - ce) / tail)
    for tail, ce in zip(tail_adjacent, ce_adjacent, strict=True):
        if tail is not None and ce is not None:
            shifts.append(ce - tail)
    relative_loss = median_or_none(losses)
    adjacent_shift = median_or_none(shifts)
    return {
        "m2b_attention_drift": {
            "tail_exact_l09_l14": tail_exact,
            "ce_exact_l09_l14": ce_exact,
            "tail_adjacent_l09_l14": tail_adjacent,
            "ce_adjacent_l09_l14": ce_adjacent,
            "measurement_counts_l09_l14": [len(values("tail", layer, "exact_letter_mass")) for layer in (9, 14)],
            "relative_exact_mass_loss": relative_loss,
            "adjacent_mass_shift": adjacent_shift,
            "fires": bool(relative_loss is not None and relative_loss >= 0.15 and adjacent_shift is not None and adjacent_shift > 0),
        }
    }


def attention_layer_selection(text_config: Any) -> tuple[list[int], int, int]:
    layer_types = list(getattr(text_config, "layer_types", []))
    num_layers = int(text_config.num_hidden_layers)
    num_shared = int(text_config.num_kv_shared_layers)
    first_shared = num_layers - num_shared
    if len(layer_types) != num_layers:
        raise ValueError(f"layer_types has {len(layer_types)} entries for {num_layers} layers")
    full = [index for index, kind in enumerate(layer_types) if kind == FULL_LAYER_TYPE]
    sliding_before = [index for index in range(first_shared) if layer_types[index] == SLIDING_LAYER_TYPE]
    if not sliding_before:
        raise ValueError("no sliding attention layer before the KV-sharing boundary")
    selected = sorted(set(full + [sliding_before[-1]]))
    return selected, first_shared, sliding_before[-1]


def run_m2_attention(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    output_dir: Path,
    started: float,
    smoke: bool = False,
) -> dict[str, Any]:
    text_config = model_text_config(model)
    num_layers = int(text_config.num_hidden_layers)
    attention_layers, first_shared, last_sliding = attention_layer_selection(text_config)
    pad_token_id = int(getattr(text_config, "pad_token_id", 0) or 0)
    selected = select_attention_rows(rows)
    if smoke:
        selected = selected[:2]
    for row in selected:
        row["prompt_layout"] = prompt_layout(tokenizer, row["prompt"], row["letters"])
    previous_attention_implementation = getattr(text_config, "_attn_implementation", None) or "sdpa"
    set_attention = attention_setter(model)
    if callable(set_attention):
        set_attention("eager")
    measurements: list[dict[str, Any]] = []
    passes_started = time.monotonic()
    for adapter in ("base", "tail", "ce"):
        for start in range(0, len(selected), ATTENTION_BATCH_SIZE):
            reject_deadline_passed(started)
            batch_rows = selected[start : start + ATTENTION_BATCH_SIZE]
            sequences = []
            alignments = []
            for row in batch_rows:
                completion_text, completion_valid, completion_kind = completion_for_attention(row)
                completion = completion_alignment(tokenizer, completion_text)
                sequences.append(list(row["prompt_ids"]) + list(completion["ids"]))
                alignments.append(
                    {
                        "completion": completion,
                        "completion_valid": completion_valid,
                        "completion_kind": completion_kind,
                    }
                )
            encoded = pad_batch(sequences, pad_token_id, device)
            with adapter_context(model, adapter), torch.inference_mode():
                output = model(
                    **encoded,
                    output_attentions=True,
                    output_hidden_states=False,
                    use_cache=False,
                )
            batch_measurements = attention_measurements(
                output.attentions,
                batch_rows,
                alignments,
                num_layers,
                attention_layers,
            )
            for measurement in batch_measurements:
                measurement["adapter"] = adapter
            measurements.extend(batch_measurements)
            del output, batch_measurements
    if callable(set_attention):
        set_attention(previous_attention_implementation)
    aggregates = summarize_attention(measurements)
    decisions = m2_decision_inputs(measurements)
    document = {
        "schema": 1,
        "experiment": "M2 letter-pointer attention audit",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "attention": {
            "implementation": "eager",
            "layers": attention_layers,
            "first_kv_shared_layer": first_shared,
            "last_sliding_before_boundary": last_sliding,
        },
        "selection": {"rows": len(selected), "seed": SELECTION_SEED + 1},
        "runtime": {"wall_seconds": time.monotonic() - passes_started, "batch_size": ATTENTION_BATCH_SIZE},
        "decision_inputs": decisions,
        "aggregates": aggregates,
    }
    validate_m2_document(document)
    write_json(output_dir / "m2-attention.json", document)
    return document


def select_decode_rows(panel_rows: dict[str, dict[str, dict[str, Any]]], seed: int = SELECTION_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed + 2)
    rows = []
    for panel in M1_PANELS:
        eligible = sorted(panel_rows[panel].values(), key=lambda row: row["id"])
        rows.extend(rng.sample(eligible, 75))
    for index, row in enumerate(rows):
        row["decode_row_index"] = index
    return rows


def trim_generated_tokens(token_ids: list[int], stop_ids: set[int], pad_token_id: int) -> list[int]:
    trimmed = []
    for token in token_ids:
        if int(token) in stop_ids or int(token) == pad_token_id:
            break
        trimmed.append(int(token))
    return trimmed


def sequence_logprobs_from_scores(scores: Any, sequences: torch.Tensor, prompt_width: int, stop_ids: set[int], pad_token_id: int) -> list[dict[str, Any]]:
    rows = []
    batch = sequences.shape[0]
    step_count = len(scores)
    token_steps = sequences[:, prompt_width : prompt_width + step_count]
    step_logprobs = torch.zeros((batch, step_count), dtype=torch.float32, device=sequences.device)
    for step, score in enumerate(scores):
        logprobs = torch.log_softmax(score.float(), dim=-1)
        step_logprobs[:, step] = logprobs.gather(1, token_steps[:, step : step + 1]).squeeze(1)
    step_logprobs_cpu = step_logprobs.cpu()
    generated_cpu = sequences[:, prompt_width:].detach().cpu()
    for batch_index in range(batch):
        generated = [int(value) for value in generated_cpu[batch_index].tolist()]
        kept = trim_generated_tokens(generated, stop_ids, pad_token_id)
        scored_ids = kept[:step_count]
        total = float(step_logprobs_cpu[batch_index, : len(scored_ids)].sum().item()) if scored_ids else 0.0
        rows.append({"token_ids": tuple(scored_ids), "seqlogprob": total})
    return rows


def generate_letter_draws(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    adapter: str,
    device: torch.device,
    started: float,
    draws: int = DECODE_DRAWS,
    sequence_batch: int = DECODE_SEQUENCE_BATCH,
) -> list[dict[str, Any]]:
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = 0
    turn_id = tokenizer.convert_tokens_to_ids("<turn|>")
    stop_ids = {int(value) for value in (tokenizer.eos_token_id, turn_id) if isinstance(value, int) and value >= 0}
    config_eos = getattr(model.config, "eos_token_id", None)
    if isinstance(config_eos, int):
        stop_ids.add(config_eos)
    elif isinstance(config_eos, list | tuple):
        stop_ids.update(int(value) for value in config_eos)
    rows_per_batch = max(1, sequence_batch // draws)
    results = []
    torch.manual_seed(SELECTION_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SELECTION_SEED)
    with adapter_context(model, adapter):
        for start in range(0, len(rows), rows_per_batch):
            reject_deadline_passed(started)
            batch_rows = rows[start : start + rows_per_batch]
            repeated_prompts = []
            owners = []
            for row_index, row in enumerate(batch_rows):
                ids = prompt_ids(tokenizer, str(row["prompt"]))
                for draw_index in range(draws):
                    repeated_prompts.append(ids)
                    owners.append((row_index, draw_index))
            width = max(len(ids) for ids in repeated_prompts)
            input_ids = torch.full((len(repeated_prompts), width), int(pad_token_id), dtype=torch.long)
            attention_mask = torch.zeros_like(input_ids)
            for index, ids in enumerate(repeated_prompts):
                input_ids[index, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
                attention_mask[index, width - len(ids) :] = 1
            max_new_tokens = max(max_tokens_for_letters(str(row["letters"])) for row in batch_rows)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=int(pad_token_id),
                    eos_token_id=sorted(stop_ids),
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                )
            sequence_rows = sequence_logprobs_from_scores(
                generated.scores,
                generated.sequences,
                width,
                stop_ids,
                int(pad_token_id),
            )
            decoded = []
            for batch_index in range(generated.sequences.shape[0]):
                token_ids = sequence_rows[batch_index]["token_ids"]
                text = tokenizer.decode(list(token_ids), skip_special_tokens=True, clean_up_tokenization_spaces=False)
                decoded.append(" ".join(str(text).strip().split()))
            grouped: list[list[dict[str, Any]]] = [[] for _row in batch_rows]
            for sequence_index, (owner, _draw_index) in enumerate(owners):
                grouped[owner].append(
                    {
                        "text": decoded[sequence_index],
                        "token_ids": sequence_rows[sequence_index]["token_ids"],
                        "seqlogprob": sequence_rows[sequence_index]["seqlogprob"],
                    }
                )
            for row, sequences in zip(batch_rows, grouped, strict=True):
                valid_count = sum(1 for sequence in sequences if letters_match(sequence["text"], str(row["letters"])))
                candidates = candidates_from_sequences(sequences, str(row["letters"]))
                ranked = rank_candidates(candidates, "seqlogprob", 1.0)
                target_index = -1
                wanted = normalize_words(str(row["target"]))
                for index, candidate in enumerate(ranked):
                    if normalize_words(str(candidate["text"])) == wanted:
                        target_index = index
                        break
                results.append(
                    {
                        "id": row["id"],
                        "panel": row["panel"],
                        "adapter": adapter,
                        "draws": len(sequences),
                        "valid_draws": valid_count,
                        "valid_draw_rate": valid_count / len(sequences) if sequences else 0.0,
                        "unique_valid_candidates": len(ranked),
                        "exact_words_at_3": exact_at_k(str(row["target"]), ranked, 3),
                        "target_index": target_index,
                        "pool_hit": target_index >= 0,
                        "top_candidates": [
                            {
                                "text": candidate["text"],
                                "count": candidate["count"],
                                "seqlogprob": candidate.get("seqlogprob", 0.0),
                            }
                            for candidate in ranked[:5]
                        ],
                    }
                )
            del generated, sequence_rows, input_ids, attention_mask
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def summarize_decode(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        grouped[(row["adapter"], row["panel"])].append(row)
    summaries = []
    for (adapter, panel), rows in sorted(grouped.items()):
        count = len(rows)
        summaries.append(
            {
                "adapter": adapter,
                "panel": panel,
                "rows": count,
                "valid_draw_rate": sum(row["valid_draw_rate"] for row in rows) / count,
                "exact_words_at_3_rate": sum(1 for row in rows if row["exact_words_at_3"]) / count,
                "pool_hit_rate": sum(1 for row in rows if row["pool_hit"]) / count,
                "valid_draws": sum(row["valid_draws"] for row in rows),
                "draws": sum(row["draws"] for row in rows),
            }
        )
    return summaries


def m2b_decision_inputs(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    def get(adapter: str, panel: str, field: str) -> float | None:
        for row in summaries:
            if row["adapter"] == adapter and row["panel"] == panel:
                return float(row[field])
        return None

    tail_long = get("tail", "val-long-u", "valid_draw_rate")
    hybrid_long = get("hybrid_kv_tail_upper_ce", "val-long-u", "valid_draw_rate")
    tail_everyday = get("tail", "val-everyday-u", "exact_words_at_3_rate")
    ce_everyday = get("ce", "val-everyday-u", "exact_words_at_3_rate")
    hybrid_everyday = get("hybrid_kv_tail_upper_ce", "val-everyday-u", "exact_words_at_3_rate")
    valid_retention = hybrid_long / tail_long if tail_long and hybrid_long is not None and tail_long > 0 else None
    ce_gain = ce_everyday - tail_everyday if ce_everyday is not None and tail_everyday is not None else None
    hybrid_gain = hybrid_everyday - tail_everyday if hybrid_everyday is not None and tail_everyday is not None else None
    gain_retention = hybrid_gain / ce_gain if ce_gain and hybrid_gain is not None and ce_gain > 0 else None
    return {
        "m2a_kv_boundary": {
            "tail_long_valid_draw_rate": tail_long,
            "hybrid_tail_lower_ce_upper_long_valid_draw_rate": hybrid_long,
            "valid_rate_retention": valid_retention,
            "tail_everyday_exact_at_3": tail_everyday,
            "ce_everyday_exact_at_3": ce_everyday,
            "hybrid_tail_lower_ce_upper_everyday_exact_at_3": hybrid_everyday,
            "ce_everyday_gain_over_tail": ce_gain,
            "hybrid_everyday_gain_over_tail": hybrid_gain,
            "everyday_gain_retention": gain_retention,
            "fires": bool(valid_retention is not None and valid_retention >= 0.95 and gain_retention is not None and gain_retention >= 0.70),
        }
    }


def run_m2b(
    model: Any,
    tokenizer: Any,
    panel_rows: dict[str, dict[str, dict[str, Any]]],
    device: torch.device,
    output_dir: Path,
    started: float,
    smoke: bool = False,
) -> dict[str, Any]:
    rows = select_decode_rows(panel_rows)
    if smoke:
        rows = rows[:2]
    decode_started = time.monotonic()
    results = []
    for adapter in ("tail", "ce", "hybrid_kv_tail_upper_ce", "hybrid_kv_ce_upper_tail"):
        results.extend(generate_letter_draws(model, tokenizer, rows, adapter, device, started))
    summaries = summarize_decode(results)
    decisions = m2b_decision_inputs(summaries)
    document = {
        "schema": 1,
        "experiment": "M2b causal KV-boundary adapter swap",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "decode": {
            "draws": DECODE_DRAWS,
            "temperature": 1.0,
            "top_p": 1.0,
            "filter": "letter-valid draws only",
            "ranking": "sequence log-probability with logsumexp over duplicate tokenizations",
            "implementation": "PyTorch generate inside the probe container",
        },
        "selection": {"rows": len(rows), "seed": SELECTION_SEED + 2, "per_panel": 75},
        "runtime": {"wall_seconds": time.monotonic() - decode_started},
        "decision_inputs": decisions,
        "summaries": summaries,
        "rows": results,
    }
    validate_m2b_document(document)
    write_json(output_dir / "m2b-layer-swap.json", document)
    return document


def indexed_panel_rows() -> dict[str, dict[str, dict[str, Any]]]:
    panels = {}
    for panel in M1_PANELS:
        rows = load_rows(VALIDATION_DIR / f"{panel}.jsonl")
        panels[panel] = {str(row["id"]): row for row in rows}
    return panels


def ensure_hybrid_adapters(first_shared_layer: int) -> dict[str, dict[str, Any]]:
    specs = (
        ("hybrid_kv_tail_upper_ce", TAIL_ADAPTER, CE_ADAPTER, HYBRID_TAIL_LOWER_CE_UPPER),
        ("hybrid_kv_ce_upper_tail", CE_ADAPTER, TAIL_ADAPTER, HYBRID_CE_LOWER_TAIL_UPPER),
    )
    receipts = {}
    for name, lower, upper, output in specs:
        if output.exists():
            receipt = verify_hybrid_receipt(output)
            if int(receipt["first_shared_layer"]) != first_shared_layer:
                raise ValueError(f"existing hybrid {output} has boundary {receipt['first_shared_layer']}, need {first_shared_layer}")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            receipt = build_hybrid_adapter(lower, upper, output, first_shared_layer)
        receipts[name] = receipt
    return receipts


def attach_adapters(base: Any) -> Any:
    from peft import PeftModel  # noqa: PLC0415 - only present in the training image

    model = PeftModel.from_pretrained(base, str(TAIL_ADAPTER), adapter_name="tail")
    model.load_adapter(str(CE_ADAPTER), adapter_name="ce")
    model.load_adapter(str(HYBRID_TAIL_LOWER_CE_UPPER), adapter_name="hybrid_kv_tail_upper_ce")
    model.load_adapter(str(HYBRID_CE_LOWER_TAIL_UPPER), adapter_name="hybrid_kv_ce_upper_tail")
    model.set_adapter("tail")
    model.eval()
    return model


def probe_documents(output_dir: Path, smoke: bool = False, batch_size: int = DEFAULT_BATCH_SIZE) -> dict[str, Any]:
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoConfig  # noqa: PLC0415 - only needed inside the training image

    config = AutoConfig.from_pretrained(BASE_MODEL, revision=REVISION)
    text_config = text_config_of(config)
    num_layers = int(text_config.num_hidden_layers)
    first_shared = num_layers - int(text_config.num_kv_shared_layers)
    adapter_hashes = {
        "tail": verify_adapter_hashes(TAIL_ADAPTER, dict(PINNED_FRESH_ADAPTER_SHA256)),
        "ce": verify_adapter_hashes(CE_ADAPTER, CE_ADAPTER_SHA256),
    }
    hybrid_receipts = ensure_hybrid_adapters(first_shared)
    for name, receipt in hybrid_receipts.items():
        adapter_hashes[name] = dict(receipt["output_sha256"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, base = load_model_and_tokenizer(BASE_MODEL, REVISION, None, device)
    model = attach_adapters(base)
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    if int(selection.get("seed", -1)) != SELECTION_SEED:
        raise ValueError(f"selection seed mismatch in {SELECTION_PATH}")
    selected = list(selection["rows"])
    if smoke:
        selected = selected[:8]
    panels = indexed_panel_rows()
    runtime_rows = build_runtime_rows(tokenizer, selected, panels)
    vocab_size = int(text_config.vocab_size)
    letter_matrix = build_letter_masks(tokenizer, vocab_size, device)

    m1 = run_m1(model, tokenizer, runtime_rows, letter_matrix, device, output_dir, started, batch_size, smoke=smoke)
    m2 = run_m2_attention(model, tokenizer, runtime_rows, device, output_dir, started, smoke=smoke)
    m2b = run_m2b(model, tokenizer, panels, device, output_dir, started, smoke=smoke)
    wall = time.monotonic() - started
    summary = {
        "schema": 1,
        "experiment": "mechanistic probe summary",
        "status": "ok",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "artifacts": {
            "m1": str(output_dir / "m1-logit-lens.json"),
            "m2_attention": str(output_dir / "m2-attention.json"),
            "m2b_layer_swap": str(output_dir / "m2b-layer-swap.json"),
        },
        "adapter_sha256": adapter_hashes,
        "hybrid_receipts": hybrid_receipts,
        "decision_inputs": {
            **m1["decision_inputs"],
            **m2["decision_inputs"],
            **m2b["decision_inputs"],
        },
        "decision_rules": {
            "m1a_fires": m1["decision_inputs"]["m1a"]["fires"],
            "m1b_fires": m1["decision_inputs"]["m1b"]["fires"],
            "m2a_fires": m2b["decision_inputs"]["m2a_kv_boundary"]["fires"],
            "m2b_fires": m2["decision_inputs"]["m2b_attention_drift"]["fires"],
        },
        "time": {
            "wall_seconds": wall,
            "hard_cap_seconds": HARD_CAP_SECONDS,
            "internal_budget_seconds": INTERNAL_TIME_BUDGET_SECONDS,
            "expected_wall_seconds_estimate": EXPECTED_WALL_SECONDS,
        },
        "cost": {
            "h100_hourly_usd": H100_HOURLY_COST_USD,
            "actual_at_wall_time_usd": H100_HOURLY_COST_USD * wall / 3600.0,
            "expected_usd_estimate": H100_HOURLY_COST_USD * EXPECTED_WALL_SECONDS / 3600.0,
            "hard_cap_usd": H100_HOURLY_COST_USD * HARD_CAP_SECONDS / 3600.0,
        },
    }
    validate_probe_summary(summary)
    write_json(output_dir / "summary.json", summary)
    return summary


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=HARD_CAP_SECONDS)
def probe(output_dir: str, commit: str, digest: str, smoke: bool = False, batch_size: int = DEFAULT_BATCH_SIZE) -> int:
    started = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "billing", "mech-probe"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    destination = Path(output_dir)
    try:
        summary = probe_documents(destination, smoke=smoke, batch_size=batch_size)
        returncode = 0
        error = None
    except Exception as exc:  # noqa: BLE001 - the job must write a receipt before its nonzero exit
        traceback.print_exc()
        returncode = 2
        error = {"type": type(exc).__name__, "message": str(exc)}
        summary = {
            "schema": 1,
            "experiment": "mechanistic probe summary",
            "status": "failed",
            "error": error,
            "time": {"wall_seconds": time.time() - started, "hard_cap_seconds": HARD_CAP_SECONDS},
        }
        try:
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "summary.json", summary)
        except Exception:
            traceback.print_exc()
    elapsed = time.time() - started
    billed = math.ceil(elapsed)
    record = {
        "job": "mech-probe",
        "output_dir": output_dir,
        "commit": commit,
        "image_digest": digest,
        "billed_seconds": billed,
        "returncode": returncode,
    }
    if error:
        record["error"] = error
    name = time.strftime("mech-probe-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    print(f"modal_billed_seconds={billed}", flush=True)
    print(f"mech_probe_status={summary.get('status')}", flush=True)
    return returncode


@app.local_entrypoint()
def main(
    output_dir: str = "/mnt/halo/mech-probe/results/latest",
    smoke: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    commit = repo_commit()
    digest = image_digest()
    rc = probe.remote(output_dir, commit, digest, smoke, batch_size)
    raise SystemExit(rc)
