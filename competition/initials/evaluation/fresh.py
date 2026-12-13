"""Turn newly written exchanges into sealed first-letter evaluation items."""

# ruff: noqa: T201
import argparse
import random
from pathlib import Path
from typing import Any

from ._compat import build_prompt, letters_for
from .jsonl import canonical_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl


def _history(value: Any, row_id: str) -> list[tuple[str, str]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{row_id}: history must be a list")
    turns: list[tuple[str, str]] = []
    for index, turn in enumerate(value, 1):
        if isinstance(turn, dict):
            speaker, text = turn.get("speaker"), turn.get("text")
        elif isinstance(turn, (list, tuple)) and len(turn) == 2:
            speaker, text = turn
        else:
            raise ValueError(f"{row_id}: history turn {index} must be a pair or an object")
        speaker = str(speaker)
        if speaker not in {"A", "B"}:
            raise ValueError(f"{row_id}: history speakers must already be labelled A or B")
        turns.append((speaker, str(text)))
    return turns


def _target(row: dict[str, Any], row_id: str) -> str:
    for field in ("sentence", "target", "answer"):
        if isinstance(row.get(field), str) and row[field].strip():
            return row[field].strip()
    raise ValueError(f"{row_id}: row needs a sentence, target or answer field")


def load_new_dialogs(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen: set[str] = set()
    for index, source_row in enumerate(read_jsonl(path), 1):
        sentence = _target(source_row, f"row {index}")
        row_id = str(source_row.get("id") or f"fresh-{sha256_text(canonical_json(source_row))[:16]}")
        if row_id in seen:
            raise ValueError(f"duplicate row id {row_id!r}")
        seen.add(row_id)
        history = _history(source_row.get("history"), row_id)
        letters = letters_for(sentence)
        row = {"id": row_id, "history": history, "sentence": sentence, "letters": letters}
        if source_row.get("pair"):
            row["pair"] = str(source_row["pair"])
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def eval_input_rows(
    rows: list[dict[str, Any]], source: str, split: str, extra_meta_keys: tuple[str, ...] = ("pair",)
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    model_rows = []
    answer_rows = []
    for row in rows:
        prompt = build_prompt(row["history"], row["letters"])
        meta = {
            "source": source,
            "license": "private-input",
            "group": str(row.get("pair") or row["id"]),
            "split": split,
            "letters": row["letters"],
            "noise": "clean",
            "wording": "new",
        }
        for key in extra_meta_keys:
            if row.get(key):
                meta[key] = row[key]
        model_rows.append({"id": row["id"], "messages": [{"role": "user", "content": prompt}], "meta": meta})
        answer_rows.append({"id": row["id"], "answer": row["sentence"], "answer_sha256": sha256_text(row["sentence"])})
    return model_rows, answer_rows


def build_files(dialogs_path: Path, output_dir: Path, seed: int) -> dict[str, str]:
    rows = load_new_dialogs(dialogs_path)
    random.Random(seed).shuffle(rows)
    model_rows, answer_rows = eval_input_rows(rows, "fresh", "fresh")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model-input.jsonl"
    answers_path = output_dir / "hidden-answers.jsonl"
    write_jsonl(model_path, model_rows)
    write_jsonl(answers_path, answer_rows)
    manifest = {
        "schema": 1,
        "seed": seed,
        "rows": len(rows),
        "model_input": {"path": str(model_path), "sha256": sha256_file(model_path)},
        "hidden_answers": {"path": str(answers_path), "sha256": sha256_file(answers_path)},
    }
    write_json(output_dir / "manifest.json", manifest)
    return {"model_input": manifest["model_input"]["sha256"], "hidden_answers": manifest["hidden_answers"]["sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sealed evaluation items from new exchanges")
    parser.add_argument("--dialogs", required=True, type=Path, help="JSONL with id, history and sentence")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output-dir", type=Path, help="default: results/fresh/seed-<seed>")
    args = parser.parse_args()
    output_dir = args.output_dir or Path("results") / "fresh" / f"seed-{args.seed}"
    hashes = build_files(args.dialogs, output_dir, args.seed)
    print(f"model_input_sha256={hashes['model_input']}")
    print(f"hidden_answers_sha256={hashes['hidden_answers']}")
    print(f"wrote {output_dir}")


if __name__ == "__main__":
    main()
