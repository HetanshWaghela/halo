"""Normalize typed first-letter input."""

APOSTROPHE_CHARS = {"'", "\u2018", "\u2019", "\u02bc"}


def typed_letters(text: str) -> str:
    """Convert compact or spaced typed input to the spaced letter line used in training rows."""
    head = (text or "").split("/", 1)[0].strip().lower()
    if not head:
        raise ValueError("type at least one letter")
    if any(char.isspace() for char in head):
        tokens = [token for token in head.split() if token not in APOSTROPHE_CHARS]
    else:
        tokens = []
        digits = []
        for char in head:
            if char.isdecimal():
                digits.append(char)
                continue
            if digits:
                tokens.append("".join(digits))
                digits = []
            if not char.isspace() and char not in APOSTROPHE_CHARS:
                tokens.append(char)
        if digits:
            tokens.append("".join(digits))
    if not tokens:
        raise ValueError("type at least one letter")
    return " ".join(tokens)
