"""Prompt construction for first-letter completion rows."""

from collections.abc import Sequence

MAX_HISTORY_TURNS = 6
TASK_INSTRUCTION = "Write the full sentence meant by the spaced first letters, using the conversation so far."
TEMPLATE_MARKERS = (
    "<|",
    "<start_of_turn>",
    "<end_of_turn>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
)


def contains_template_marker(text: str) -> bool:
    return any(marker in text for marker in TEMPLATE_MARKERS)


def clean_prompt_field(text: str) -> str:
    """Collapse whitespace and neutralize template-like angle and square brackets."""
    text = " ".join(str(text).split())
    return text.replace("<", "‹").replace(">", "›").replace("[", "［").replace("]", "］")


def build_prompt(history: Sequence[tuple[str, str]], letters: str) -> str:
    """Build the user prompt from labelled turns and typed letters."""
    lines: list[str] = []
    recent = list(history)[-MAX_HISTORY_TURNS:]
    if recent:
        lines.append("Conversation so far:")
        for speaker, text in recent:
            if speaker not in {"A", "B"}:
                raise ValueError(f"speaker must be A or B, got {speaker!r}")
            lines.append(f"{speaker}: {clean_prompt_field(text)}")
    else:
        lines.append("Conversation so far: (none)")
    lines.extend(["", f"Letters: {clean_prompt_field(letters)}"])
    return "\n".join(lines)


def build_instructed_messages(prompt: str, examples: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Build few-shot chat messages for the instructed evaluation variant."""
    messages: list[dict[str, str]] = []
    for example in examples:
        messages.append({"role": "user", "content": str(example["prompt"])})
        messages.append({"role": "assistant", "content": str(example["answer"])})
    messages.append({"role": "user", "content": f"{TASK_INSTRUCTION}\n\n{prompt}"})
    return messages


def replace_prompt_letters(prompt: str, letters: str) -> str:
    marker = "\nLetters: "
    if marker not in prompt:
        raise ValueError("prompt has no Letters line")
    prefix, _ = prompt.rsplit(marker, 1)
    return prefix + marker + clean_prompt_field(letters)
