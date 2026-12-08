import argparse
import json
import sys
from pathlib import Path

from competition.initials.common.letters import letters_for
from competition.initials.data.noise import apply_error_rate, apply_noise, stable_rng

TRAIN_KINDS = {"neighbour", "skipped", "doubled", "extra", "spelled"}
RATE_BY_SUFFIX = {"003": 0.03, "007": 0.07, "013": 0.13}


def escaped(text: str) -> str:
    return " ".join(text.split()).replace("<", "‹").replace(">", "›").replace("[", "［").replace("]", "］")


def expected_letters(row: dict, seed: int) -> str:
    meta = row["meta"]
    target = row["messages"][-1]["content"]
    clean = letters_for(target)
    noise = str(meta.get("noise", "clean"))
    row_id = str(row["id"])
    if noise == "clean":
        return clean
    if noise in TRAIN_KINDS:
        key = row_id[: -len(noise) - 1]
        return apply_noise(clean, target, noise, stable_rng(seed, "train-noise", key, noise))
    if noise.startswith("error-"):
        suffix = noise.removeprefix("error-")
        key = row_id[: -len("e" + suffix) - 1]
        return apply_error_rate(clean, RATE_BY_SUFFIX[suffix], stable_rng(seed, "test-noise", key, suffix))
    raise ValueError(f"unknown noise kind {noise!r}")


def check_file(path: Path, seed: int) -> tuple[int, int, list[str]]:
    rows = 0
    mismatches = 0
    examples = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            row = json.loads(line)
            rows += 1
            problems = []
            messages = row.get("messages", [])
            meta = row.get("meta", {})
            if len(messages) != 2 or messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
                problems.append("message shape")
            target = messages[-1].get("content", "") if messages else ""
            clean = letters_for(target)
            if meta.get("clean_letters") != clean:
                problems.append("clean letters differ from target")
            try:
                expected = expected_letters(row, seed)
                if meta.get("letters") != expected:
                    problems.append("letters differ from target after noise rule")
            except Exception as error:
                problems.append(str(error))
            prompt = messages[0].get("content", "") if messages else ""
            if not prompt.endswith("Letters: " + escaped(str(meta.get("letters", "")))):
                problems.append("prompt letters differ from meta")
            if problems:
                mismatches += 1
                if len(examples) < 5:
                    examples.append(f"{path}:{number}: {', '.join(problems)}")
    return rows, mismatches, examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate row letters against target sentences")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = 0
    mismatches = 0
    examples = []
    for path in args.files:
        file_rows, file_mismatches, file_examples = check_file(path, args.seed)
        rows += file_rows
        mismatches += file_mismatches
        examples.extend(file_examples)
    verdict = "PASS" if mismatches == 0 else "FAIL"
    print(f"A2 {verdict}: {mismatches} mismatches between letters and target in {rows} rows")
    for example in examples[:5]:
        print(example)
    sys.exit(0 if mismatches == 0 else 1)


if __name__ == "__main__":
    main()
