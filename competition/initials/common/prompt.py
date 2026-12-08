"""Prompt construction for first-letter completion rows."""

from collections.abc import Sequence

MAX_HISTORY_TURNS = 6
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


def _clean_field(text: str) -> str:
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
            lines.append(f"{speaker}: {_clean_field(text)}")
    else:
        lines.append("Conversation so far: (none)")
    lines.extend(["", f"Letters: {_clean_field(letters)}"])
    return "\n".join(lines)
