"""Imports shared row-building functions whether the package is run from the repository root or from initials/."""

try:
    from ..common.letters import letters_for
    from ..common.prompt import build_prompt
except (ImportError, ValueError):
    from common.letters import letters_for
    from common.prompt import build_prompt

__all__ = ["build_prompt", "letters_for"]
