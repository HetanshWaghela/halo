"""Imports shared row-building functions whether the package is run from the repository root or from initials/."""

try:
    from ..common.letters import letters_for, slots_match, slots_prefix_match
    from ..common.prompt import (
        TASK_INSTRUCTION,
        build_instructed_messages,
        build_prompt,
        clean_prompt_field,
        replace_prompt_letters,
    )
except (ImportError, ValueError):
    from common.letters import letters_for, slots_match, slots_prefix_match
    from common.prompt import (
        TASK_INSTRUCTION,
        build_instructed_messages,
        build_prompt,
        clean_prompt_field,
        replace_prompt_letters,
    )

__all__ = [
    "TASK_INSTRUCTION",
    "build_instructed_messages",
    "build_prompt",
    "clean_prompt_field",
    "letters_for",
    "replace_prompt_letters",
    "slots_match",
    "slots_prefix_match",
]
