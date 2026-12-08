"""Run the CPU golden checks for the pinned tokenizer and Halo's completion collator."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: E402

from halo.data.collators.factory import select_data_collator  # noqa: E402
from halo.data.pipeline.text_rows import build_chat_row_processor  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
MARKER = "<|turn>model\n"
FIXTURES = Path(__file__).with_name("fixtures.jsonl")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def one_token_letters(tokenizer, rows: list[dict]) -> list[str]:
    failures = []
    for row in rows:
        for letter in row["meta"]["letters"].split():
            if not (len(letter) == 1 and letter.isalpha()):
                continue
            ids = tokenizer.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                failures.append(f"{row['id']}:{letter}:{ids}")
    return failures


def marker_checks(tokenizer, rows: list[dict]) -> list[str]:
    failures = []
    marker_ids = tokenizer.encode(MARKER, add_special_tokens=False)
    end_id = tokenizer.convert_tokens_to_ids("<turn|>")
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        count = sum(ids[i : i + len(marker_ids)] == marker_ids for i in range(len(ids) - len(marker_ids) + 1))
        if count != 1:
            failures.append(f"{row['id']}:marker-count={count}")
        if end_id not in ids:
            failures.append(f"{row['id']}:missing-end")
    return failures


def prompt_parity(tokenizer, rows: list[dict]) -> list[str]:
    failures = []
    for row in rows:
        train = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        generation = tokenizer.apply_chat_template(
            row["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        answer = row["messages"][-1]["content"]
        if not train.startswith(generation):
            failures.append(f"{row['id']}:prefix")
        elif train[len(generation) :] != answer + "<turn|>\n":
            failures.append(f"{row['id']}:suffix={train[len(generation) :]!r}")
    return failures


def collate_rows(tokenizer, rows: list[dict], model_config, generation_config):
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    processor = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=1024,
        conversation_field="messages",
        eos_token_ids=eos_ids,
    )
    encoded = [processor(row) for row in rows]
    collator = select_data_collator(
        tokenizer=tokenizer,
        padding_free=False,
        packing=False,
        train_on_completions_only=True,
        assistant_message_template=MARKER,
        model_config=model_config,
        generation_config=generation_config,
        per_device_train_batch_size=8,
    )
    return collator(encoded), encoded, eos_ids


def label_report(tokenizer, batch, rows: list[dict]) -> tuple[list[str], list[dict]]:
    failures = []
    details = []
    marker_len = len(tokenizer.encode(MARKER, add_special_tokens=False))
    end_id = tokenizer.convert_tokens_to_ids("<turn|>")
    for index, row in enumerate(rows):
        labels = batch["labels"][index]
        mask = batch["attention_mask"][index].bool()
        trained = [
            int(token)
            for token, keep, real in zip(batch["input_ids"][index], labels, mask, strict=False)
            if real and int(keep) != -100
        ]
        input_ids = [int(token) for token, real in zip(batch["input_ids"][index], mask, strict=False) if real]
        marker = tokenizer.encode(MARKER, add_special_tokens=False)
        marker_at = next(
            (i for i in range(len(input_ids) - len(marker) + 1) if input_ids[i : i + len(marker)] == marker), -1
        )
        answer_start = marker_at + marker_len if marker_at >= 0 else -1
        label_values = [int(token) for token, real in zip(labels, mask, strict=False) if real]
        before_marker = input_ids[:marker_at] if marker_at >= 0 else input_ids
        trained_before = sum(1 for pos, value in enumerate(label_values[: len(before_marker)]) if value != -100)
        answer_ids = tokenizer.encode(row["messages"][-1]["content"], add_special_tokens=False)
        answer_positions = input_ids[answer_start : answer_start + len(answer_ids)] if answer_start >= 0 else []
        answer_trained = (
            answer_positions == answer_ids
            and all(label_values[answer_start + offset] != -100 for offset in range(len(answer_positions)))
            if answer_start >= 0
            else False
        )
        end_trained = end_id in trained
        if trained_before:
            failures.append(f"{row['id']}:prompt-trained={trained_before}")
        if not answer_trained:
            failures.append(f"{row['id']}:answer-not-trained")
        if not end_trained:
            failures.append(f"{row['id']}:end-not-trained")
        details.append(
            {
                "id": row["id"],
                "trained_text": tokenizer.decode(trained),
                "trained_tokens": len(trained),
                "marker_tokens_in_span": sum(token in trained for token in input_ids[marker_at:answer_start])
                if marker_at >= 0
                else 0,
                "answer_text": tokenizer.decode(answer_positions),
                "end_trained": end_trained,
            }
        )
    return failures, details


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--details", type=Path, default=None)
    args = parser.parse_args()

    rows = read_rows(args.fixtures)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    generation = GenerationConfig.from_pretrained(MODEL, revision=REVISION)

    a3_failures = one_token_letters(tokenizer, rows) + marker_checks(tokenizer, rows)
    a4_failures = prompt_parity(tokenizer, rows)
    batch, _, _ = collate_rows(tokenizer, rows[:8], config, generation)
    b3_failures, details = label_report(tokenizer, batch, rows[:8])

    fixture_bytes = args.fixtures.read_bytes()
    print(f"fixtures_sha256={hashlib.sha256(fixture_bytes).hexdigest()}")
    print(
        f"A3 {'PASS' if not a3_failures else 'FAIL'} rows={len(rows) - len(one_token_letters(tokenizer, rows))}/{len(rows)}"
    )
    print(f"A4 {'PASS' if not a4_failures else 'FAIL'} rows={len(rows) - len(a4_failures)}/{len(rows)}")
    print(f"B3-CPU {'PASS' if not b3_failures else 'FAIL'} rows={len(rows[:8]) - len(b3_failures)}/{len(rows[:8])}")
    print("B3-CPU note=Halo completion spans include the response marker; the answer and turn terminator are trained")
    for failure in a3_failures + a4_failures + b3_failures:
        print(f"failure={failure}")
    if args.details:
        payload = {"fixtures_sha256": hashlib.sha256(fixture_bytes).hexdigest(), "labels": details}
        args.details.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"details={args.details}")
    return 1 if a3_failures or a4_failures or b3_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
