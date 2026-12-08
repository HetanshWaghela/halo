"""Build the fixed tokenizer and collator fixtures."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition.initials.common.letters import letters_for  # noqa: E402
from competition.initials.common.prompt import build_prompt  # noqa: E402

OUT = Path(__file__).with_name("fixtures.jsonl")

CASES = [
    ("I have to go to the bathroom.", []),
    ("Can you call me a taxi?", [("A", "I need to leave soon.")]),
    ("I'm ready to order now.", [("A", "What can I get you?"), ("B", "Just a minute.")]),
    ("Please close the window.", [("A", "It is cold in here.")]),
    ("I can't find my keys.", []),
    ("The meeting starts at 10 o'clock.", [("A", "When should we leave?")]),
    ("OK, but be quick.", [("A", "May I use your phone?")]),
    ("Room 101 is ready.", [("A", "Is my room available?"), ("B", "I hope so.")]),
]


def row(index: int) -> dict:
    sentence, history = CASES[index % len(CASES)]
    if index >= len(CASES) * 3:
        history = [*history, ("A", "Thanks."), ("B", "No problem."), ("A", "One more thing.")]
    elif index >= len(CASES) * 2:
        history = [*history, ("A", "Please wait a moment.")]
    elif index >= len(CASES):
        history = history[:1]
    letters = letters_for(sentence)
    prompt = build_prompt(history, letters)
    return {
        "id": f"golden-{index:02d}",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": sentence},
        ],
        "meta": {
            "source": "golden",
            "license": "CC-BY-4.0",
            "group": f"golden-{index // 8}",
            "split": "train",
            "letters": letters,
            "noise": "clean",
            "wording": "new",
        },
    }


def main() -> None:
    lines = [json.dumps(row(i), ensure_ascii=False, separators=(",", ":")) for i in range(32)]
    payload = "\n".join(lines) + "\n"
    OUT.write_text(payload, encoding="utf-8")
    print(f"wrote={OUT}")
    print(f"rows={len(lines)}")
    print(f"sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
