"""Cleaning and high-precision quality rules for the version-three mixture."""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from competition.initials.common.letters import letters_for, slot_units
from competition.initials.data.build import SLUR_RE, word_count
from competition.initials.data.contamination import normalize_words
from competition.initials.data.noise import stable_int, stable_rng

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
ANGLE_OR_BACKSLASH_RE = re.compile(r"[<>\\]")
BAD_CLOCK_RE = re.compile(r"(?<!\d)\d{1,2}:[6-9]\d(?!\d)")
PRODUCTION_COMMENT_RE = re.compile(
    r"\b(?:did(?:\s+not|n't)\s+send\s+the\s+video|did\s+you\s+paste\s+the\s+whole\s+url|"
    r"paste\s+the\s+whole\s+url|please\s+ignore\s+the\s+above\s+message|worker\.mturk\.com|@mturk\.com|"
    r"annotator\w*|annotation\w*|crowd\s*worker\w*)\b",
    re.IGNORECASE,
)
EXPLICIT_SEXUAL_TERMS = (
    r"porn\w*",
    r"incest\w*",
    r"masturbat\w*",
    r"orgasm\w*",
    r"erotic\w*",
    r"fetish\w*",
    "blowjobs?",
    "handjobs?",
    r"dildo\w*",
    "cunnilingus",
    "fellatio",
)
EXPLICIT_SEXUAL_RE = re.compile(r"\b(?:" + "|".join(EXPLICIT_SEXUAL_TERMS) + r")\b", re.IGNORECASE)
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
FIELD_LABEL_RE = re.compile(
    r"^\s*(?:name|address|phone(?:\s+number)?|postcode|post\s+code|email(?:\s+address)?)\s*:\s*",
    re.IGNORECASE,
)
TRAILING_BACKSLASH_RE = re.compile(r"(?:\\+\s*)+$")
WORD_SURFACE_RE = r"[^\W\d_]+(?:['’][^\W\d_]+)*"
REPEATED_WORD_RE = re.compile(
    rf"(?<![\w'’.!?;:&])({WORD_SURFACE_RE})(\s+)\1(?![\w'’.!?;:&])",
    re.UNICODE,
)
REPEATED_WORD_ALLOWLIST = frozenset(
    # "in" and "on" are left out: phrasal verbs repeat them legitimately ("log back in in a minute").
    # "it" and "my" are left out: their repetitions are often instructions, names or interjections.
    "a an the is are was were to of at for and or with i me we your be can".split()
)
AAC_SOURCE_EXEMPTIONS = frozenset({"aac-turk", "aac-comm2", "aac-imagine"})
TYPO_SOURCE_EXEMPTIONS = AAC_SOURCE_EXEMPTIONS
# Off: a read of 40 random drops found about half were valid rare words and names, the hardest words to predict.
V3_TYPO_FILTER = False
STRONG_CONTEXT_PROFANITY_TERMS = (
    "asshole",
    "assholes",
    "bitch",
    "bitches",
    "bitching",
    "bitchy",
    "bullshit",
    "bullshits",
    "bullshitted",
    "bullshitter",
    "bullshitters",
    "bullshitting",
    "cunt",
    "cunts",
    "fuck",
    "fucked",
    "fucker",
    "fuckers",
    "fuckin",
    "fucking",
    "fucks",
    "motherfucker",
    "motherfuckers",
    "motherfuckin",
    "motherfucking",
    "shit",
    "shits",
    "shitting",
    "shitty",
)
STRONG_CONTEXT_PROFANITY_RE = re.compile(
    r"\b(?:" + "|".join(sorted(STRONG_CONTEXT_PROFANITY_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
URL_SUFFIXES = ("com", "org", "net", "edu", "gov", "io", "co", "uk")
QUOTE_OR_BRACKET_CHARS = "\"'‘’“”()[]{}<>"
EMOTICON_TAIL_RE = re.compile(r"(?:-?[()DPpd3/\\|]|'[()])")
MINUTE_SHORTHAND_RE = re.compile(r"\d{2}(?:\D|$)")
COMMON_SENTENCE_STARTERS = frozenset(
    "a am an and are as at be because but can could did do does for had has have he hello her here hey hi his how i "
    "if in is it its let may might must my no not now okay on or please she so thank thanks that the their then there "
    "they this to we were what when where who why will with would yes you your".split()
)


def _strip_edge_punctuation(token: str) -> str:
    start = 0
    end = len(token)
    while start < end and unicodedata.category(token[start]).startswith(("P", "S")):
        start += 1
    while end > start and unicodedata.category(token[end - 1]).startswith(("P", "S")):
        end -= 1
    return token[start:end]


def lowercase_alpha_words(text: str) -> list[str]:
    words = []
    for raw in text.split():
        word = _strip_edge_punctuation(raw)
        if word and word.isalpha() and word.islower():
            words.append(word)
    return words


def _strip_quotes_and_brackets(token: str) -> str:
    return token.strip(QUOTE_OR_BRACKET_CHARS)


def _looks_like_url_or_domain(text: str, start: int, end: int) -> bool:
    token = _strip_quotes_and_brackets(text[start:end].rstrip(".,!?;:"))
    lowered = token.casefold()
    if "@" in token or lowered.startswith(("http:", "https:", "www.")):
        return True
    return any(re.search(rf"\.{re.escape(suffix)}(?:[/?#].*)?$", lowered) for suffix in URL_SUFFIXES)


def _dotted_name_or_abbreviation(text: str, dot_index: int) -> bool:
    prefix_match = re.search(r"[^\W\d_]+$", text[:dot_index], re.UNICODE)
    suffix_match = re.match(r"[^\W\d_]+", text[dot_index + 1 :], re.UNICODE)
    if not prefix_match or not suffix_match:
        return False
    prefix = prefix_match.group(0)
    suffix = suffix_match.group(0)
    if len(prefix) == 1 and prefix.isupper():
        return True
    return (
        len(suffix) > 1
        and prefix[:1].isupper()
        and suffix[:1].isupper()
        and suffix.casefold() not in COMMON_SENTENCE_STARTERS
    )


def insert_missing_sentence_spaces(text: str) -> str:
    output = []
    changed = False
    index = 0
    while index < len(text):
        char = text[index]
        output.append(char)
        if char in ".!?" and index + 1 < len(text) and text[index + 1].isalpha():
            token_start = index
            while token_start > 0 and not text[token_start - 1].isspace():
                token_start -= 1
            token_end = index + 1
            while token_end < len(text) and not text[token_end].isspace():
                token_end += 1
            insert = True
            if _looks_like_url_or_domain(text, token_start, token_end):
                insert = False
            elif char == ".":
                prefix = text[token_start:index]
                match = re.search(r"[^\W\d_]+$", prefix, re.UNICODE)
                alpha_run = match.group(0) if match else ""
                if not alpha_run or len(alpha_run) == 1 or _dotted_name_or_abbreviation(text, index):
                    insert = False
            if insert:
                output.append(" ")
                changed = True
        index += 1
    return "".join(output) if changed else text


def strip_invisible_format_characters(text: str) -> str:
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


def _keep_space_before_punctuation(match: re.Match) -> str:
    punctuation = match.group(1)
    rest = match.string[match.end() :]
    if punctuation in {":", ";"} and EMOTICON_TAIL_RE.match(rest):
        return match.group(0)
    if punctuation == ":" and MINUTE_SHORTHAND_RE.match(rest):
        return match.group(0)
    return punctuation


def collapse_repeated_words(text: str) -> str:
    previous = text
    while True:
        updated = REPEATED_WORD_RE.sub(
            lambda match: match.group(1) if match.group(1).casefold() in REPEATED_WORD_ALLOWLIST else match.group(0),
            previous,
        )
        if updated == previous:
            return previous
        previous = updated


def repair_text(text: str, *, collapse_repeats: bool = True) -> tuple[str, set[str]]:
    repaired = text
    operations = set()
    updated, count = FIELD_LABEL_RE.subn("", repaired, count=1)
    if count:
        repaired = updated
        operations.add("leading_field_label_stripped")
    updated, count = TRAILING_BACKSLASH_RE.subn("", repaired)
    if count:
        repaired = updated.rstrip()
        operations.add("trailing_backslash_stripped")
    stripped = strip_invisible_format_characters(repaired)
    if stripped != repaired:
        repaired = stripped
        operations.add("invisible_format_characters_stripped")
    updated = SPACE_BEFORE_PUNCT_RE.sub(_keep_space_before_punctuation, repaired)
    if updated != repaired:
        repaired = updated
        operations.add("whitespace_before_punctuation_removed")
    updated = insert_missing_sentence_spaces(repaired)
    if updated != repaired:
        repaired = updated
        operations.add("glued_sentence_spacing_repaired")
    if collapse_repeats:
        updated = collapse_repeated_words(repaired)
        if updated != repaired:
            repaired = updated
            operations.add("repeated_adjacent_word_collapsed")
    return repaired, operations


def repair_v3_rows(rows: Iterable[Any]) -> tuple[list[Any], dict, dict[str, list[dict]]]:
    output = []
    counts: Counter = Counter()
    examples: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        collapse_repeats = row.source not in AAC_SOURCE_EXEMPTIONS
        target, target_operations = repair_text(row.target, collapse_repeats=collapse_repeats)
        history = []
        context_operations = set()
        first_context_change = None
        for speaker, text in row.history:
            repaired_text, operations = repair_text(text, collapse_repeats=collapse_repeats)
            context_operations.update(operations)
            if operations and first_context_change is None and repaired_text != text:
                first_context_change = (text, repaired_text)
            history.append((speaker, repaired_text))
        operations = target_operations | context_operations
        if operations:
            counts["rows_repaired"] += 1
            for operation in sorted(operations):
                counts[operation] += 1
                if len(examples[operation]) < 10:
                    if operation in target_operations and target != row.target:
                        before, after, field = row.target, target, "target"
                    elif first_context_change is not None:
                        before, after, field = first_context_change[0], first_context_change[1], "context"
                    else:
                        before, after, field = row.target, target, "target"
                    examples[operation].append(
                        {
                            "source": row.source,
                            "group": row.group,
                            "turn_index": row.turn_index,
                            "field": field,
                            "before": before,
                            "after": after,
                        }
                    )
        if operations:
            output.append(replace(row, target=target, history=tuple(history), letters=letters_for(target)))
        else:
            output.append(row)
    counts["before"] = len(output)
    return output, dict(sorted(counts.items())), dict(sorted(examples.items()))


def edit_variants(word: str, alphabet: list[str]) -> set[str]:
    variants = set()
    for index in range(len(word)):
        variants.add(word[:index] + word[index + 1 :])
    for index in range(len(word)):
        for char in alphabet:
            if char != word[index]:
                variants.add(word[:index] + char + word[index + 1 :])
    for index in range(len(word) + 1):
        for char in alphabet:
            variants.add(word[:index] + char + word[index:])
    variants.discard(word)
    return variants


def likely_typo_index(pools: dict[str, list[Any]]) -> dict[str, list[str]]:
    frequencies: Counter = Counter()
    for rows in pools.values():
        for row in rows:
            frequencies.update(lowercase_alpha_words(row.target))
    frequent = {word for word, count in frequencies.items() if count >= 100}
    alphabet = sorted(set("".join(frequencies)))
    inverse: dict[str, set[str]] = defaultdict(set)
    for word in sorted(frequent):
        for variant in edit_variants(word, alphabet):
            inverse[variant].add(word)
    return {
        word: sorted(inverse[word]) for word, count in sorted(frequencies.items()) if count <= 2 and inverse.get(word)
    }


def has_card_like_digits(text: str) -> bool:
    for match in CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19:
            return True
    return False


DIGIT_RUN_RE = re.compile(r"(?<!\d)\d+(?!\d)")
PIN_WORD_RE = re.compile(r"\b(?:pin(?:\s+(?:number|code))?|pinis)\b", re.IGNORECASE)
PIN_VALUE_AFTER_RE = re.compile(
    r"\bpin(?:\s+(?:number|code))?\b(?:\s+(?:for|to|on)\s+(?:the\s+|my\s+)?(?:bank|account))?"
    r"\s*(?:(?:that\s+)?is|was|will\s+be|would\s+be|should\s+be|:|=|-|,)?\s*"
    r"(?:either\s+|maybe\s+|probably\s+|though\s+|tho\s+){0,2}(?<!\d)\d{4,6}(?!\d)",
    re.IGNORECASE,
)
PIN_VALUE_BEFORE_RE = re.compile(
    r"(?<!\d)\d{4,6}(?!\d)\s*(?:is|was)?\s*(?:my\s+|the\s+)?pin(?:\s+(?:number|code))?\b",
    re.IGNORECASE,
)
PIN_VALUE_NEXT_SENTENCE_RE = re.compile(
    r"\bpin(?:\s+(?:number|code))?\b\s*[.!?]\s*(?:it(?:'s|\s+is)\s+)?(?<!\d)\d{4,6}(?!\d)",
    re.IGNORECASE,
)
PIN_REQUEST_RE = re.compile(
    r"(?:\b(?:can|could|may|do|did|what|need|give|get|tell|provide|enter|know|have)\b[^\n.]{0,100}"
    r"\bpin(?:\s+(?:number|code))?\b|\bpin(?:\s+(?:number|code))?\b[^\n.]{0,50}\bplease\b|"
    r"\baccount\s+number\s+and\s+pin\b)",
    re.IGNORECASE,
)


def _pin_request(text: str) -> bool:
    return bool(PIN_WORD_RE.search(text) and PIN_REQUEST_RE.search(text))


PIN_INTERRUPT_RE = re.compile(
    r"\b(?:date\s+of\s+birth|security|maiden|childhood\s+pet|zip(?:\s*code)?|postal|phone|telephone)\b",
    re.IGNORECASE,
)
PIN_FILLER_WORDS = frozenset(
    "actually correct either exactly i is it it's its maybe my number oh okay one or pin second sorry that the think "
    "yes yeah have sure".split()
)


PASSWORD_TOKEN_RE = r"[A-Za-z0-9]{7,32}"
PASSWORD_VALUE_RES = (
    re.compile(
        rf"\bpassword\b(?:\s+for\s+(?:your\s+)?account)?\s*"
        rf"(?:(?:is|was)\s*[:=]?|[:=])\s*({PASSWORD_TOKEN_RE})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:new|temporary|temp|generated)\s+password\b"
        rf"(?:\s+for\s+(?:you|your\s+account))?\s*"
        rf"(?:(?:is|was)\s*)?[:=]?\s*({PASSWORD_TOKEN_RE})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bpassword\s+(?:has\s+)?been\s+(?:generated|made|created)\s*[:=]?\s*"
        rf"({PASSWORD_TOKEN_RE})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b({PASSWORD_TOKEN_RE})\s+is\s+(?:your\s+)?(?:new\s+|temporary\s+|temp\s+)?password\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bpassword\s+((?=[A-Za-z0-9]*\d)[A-Za-z0-9]{7,32})\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\bpassword\s+({PASSWORD_TOKEN_RE})\b", re.IGNORECASE),
)
PASSWORD_STOPWORDS = frozenset(
    "assistance authentication changed complexity correct creation encrypted expired expiration expires generated help passcode password "
    "incorrect invalid length manager missing necessary needed personal policy policies practices precautions private "
    "recovery required requirement requirements reset secure security strong unknown updated valid weak wrong".split()
)
PASSWORD_PROMPT_RE = re.compile(
    r"\b(?:new|temporary|temp)\s+password\b|\bpassword\s+(?:has\s+)?been\s+generated\b|"
    r"\bgenerated\s+(?:a\s+)?new\s+password\b",
    re.IGNORECASE,
)
PASSWORD_REQUEST_RE = re.compile(
    r"(?:\b(?:can|could|may|do|did|what|need|give|get|tell|provide|enter|know|have|get|share)\b[^\n.]{0,100}"
    r"\bpassword\b|\bpassword\b[^\n.]{0,50}\bplease\b)",
    re.IGNORECASE,
)
PASSWORD_ANSWER_TOKEN_RE = re.compile(r"(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{7,32}\Z")
CREDENTIAL_LABEL_END_RE = re.compile(r"\b(?:user\s*name|password)\s*(?:is|:)\s*[\"']?$", re.IGNORECASE)


def _password_request(text: str) -> bool:
    return bool(re.search(r"\bpassword\b", text, re.IGNORECASE) and PASSWORD_REQUEST_RE.search(text))


USERNAME_TOKEN_RE = r"(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z][A-Za-z0-9]{2,31}"
USERNAME_VALUE_RES = (
    re.compile(rf"\buser\s*name\s*(?:(?:is|was)\s*[:=]?|[:=])\s*({USERNAME_TOKEN_RE})\b", re.IGNORECASE),
    re.compile(rf"\buser\s*name\s+will\s+be\s*({USERNAME_TOKEN_RE})\b", re.IGNORECASE),
    re.compile(
        rf"\buser\s*name\s+for\s+you\s*,?\s*(?:it(?:'s|\s+is)\s*)?({USERNAME_TOKEN_RE})\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\b({USERNAME_TOKEN_RE})\s+is\s+my\s+user\s*name\b", re.IGNORECASE),
    re.compile(rf"\buser\s*name\s+({USERNAME_TOKEN_RE})\b", re.IGNORECASE),
)
USERNAME_REQUEST_RE = re.compile(
    r"(?:\b(?:can|could|may|do|did|what|need|give|get|tell|provide|enter|know|have)\b[^\n.]{0,100}\buser\s*name\b|"
    r"\buser\s*name\b[^\n.]{0,50}\bplease\b)",
    re.IGNORECASE,
)


def _username_request(text: str) -> bool:
    return bool(re.search(r"\buser\s*name\b", text, re.IGNORECASE) and USERNAME_REQUEST_RE.search(text))


SECURITY_VALUE_STOPWORDS = frozenset(
    "a an and answer are as at be can could did do does for give have i in is it me my name need no of or please "
    "question tell that the to was what when where which who why will would you your".split()
)
SECURITY_EXPLICIT_VALUE_RES = (
    re.compile(
        r"\bsecurity\s+(?:(?:question\s+)?answer|word)\b(?:\s+(?:which\s+|that\s+)?(?:is|was)\s*[:=]?|\s*[:=])\s*[\"']?"
        r"([A-Za-z][A-Za-z'’-]*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\banswer\s+to\s+(?:my\s+|your\s+)?security\s+question\b(?:\s+(?:is|was)\s*[:=]?|\s*[:=])\s*[\"']?"
        r"([A-Za-z][A-Za-z'’-]*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:(?:mother|mom|mommy|mama)'?s\s+)?maiden\s+name\b(?:\s+(?:is|was)\s*[:=]?|\s*[:=])\s*[\"']?([A-Za-z][A-Za-z'’-]*)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:mother|mom|mommy|mama)'?s\s+maiden\s+name\s+([A-Za-z][A-Za-z'’-]*)", re.IGNORECASE),
    re.compile(r"\b(?:mother|mom|mommy|mama)'?s\s+maiden\s+(?:is|was)\s+([A-Za-z][A-Za-z'’-]*)", re.IGNORECASE),
    re.compile(r"\bchildhood\s+pet(?:'s)?(?:\s+name)?\s+(?:is|was)\s+([A-Za-z][A-Za-z'’-]*)", re.IGNORECASE),
    re.compile(r"\bchildhood\s+pet\s+named\s+([A-Za-z][A-Za-z'’-]*)", re.IGNORECASE),
    re.compile(r"\b([A-Za-z][A-Za-z'’-]*)\s+is\s+my\s+childhood\s+pet\b", re.IGNORECASE),
    re.compile(
        r"\b([A-Za-z][A-Za-z'’-]*)\s+is\s+(?:the\s+)?answer\s+to\s+(?:my\s+)?(?:security|secret)\s+question\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b([A-Za-z][A-Za-z'’-]*)\s+is\s+(?:(?:my|the)\s+)?security\s+answer\b", re.IGNORECASE),
)
SECURITY_CONTEXTUAL_PET_VALUE_RES = (
    re.compile(r"\bpet(?:'s)?(?:\s+name)?\s+(?:is|was)\s+([A-Za-z][A-Za-z'’-]*)", re.IGNORECASE),
    re.compile(r"\bpet\s+named\s+([A-Za-z][A-Za-z'’-]*)", re.IGNORECASE),
    re.compile(r"\b([A-Za-z][A-Za-z'’-]*)\s+is\s+my\s+pet\b", re.IGNORECASE),
)
SECURITY_TOPIC_RE = re.compile(
    r"\b(?:(?:security\s+(?:question|answer|word)|secret\s+question)|(?:mother|mom|mommy|mama)'?s\s+maiden(?:\s+name)?|maiden\s+name|"
    r"pet\s+you\s+had\s+as\s+a\s+child|name\s+of\s+the\s+pet|childhood\s+pet)\b",
    re.IGNORECASE,
)
SECURITY_REQUEST_CUE_RE = re.compile(r"[?]|\b(?:please|need|answer|what|provide|tell|give|ask)\b", re.IGNORECASE)
SECURITY_NEGATIVE_RE = re.compile(
    r"don'?t\s+know|do\s+not\s+know|can'?t\s+remember|cannot\s+remember|can'?t\s+recall|cannot\s+recall|"
    r"forgot|no\s+idea|never\s+mind|not\s+sure|don'?t\s+recall|do\s+not\s+recall|didn'?t\s+have|"
    r"never\s+had\s+time\s+to\s+give\s+it\s+a\s+name|no\s+maiden\s+name",
    re.IGNORECASE,
)
SECURITY_NON_VALUE_RE = re.compile(
    r"^(?:yes|yeah|ok|okay|no|sure|thanks|thank\s+you|please|fine|either(?:\s+is\s+fine)?|i\s+see|oh\s+i\s+see)\W*$",
    re.IGNORECASE,
)
SECURITY_GENERIC_RESPONSE_WORDS = SECURITY_VALUE_STOPWORDS | frozenset(
    "all alright am anything correct done everything fine good great help just know maybe okay perhaps really remember right "
    "something sorry sure thank thanks thats thing use welcome yeah yes bye goodbye email oh".split()
)
SECURITY_CHOICE_RE = re.compile(
    r"\b(?:security\s+question\s+will\s+do|would\s+like\s+to\s+answer|can\s+try\s+answering|use\s+the\s+security|"
    r"go\s+ahead\s+with\s+that)\b",
    re.IGNORECASE,
)
ACCOUNT_VALUE_RE = re.compile(
    r"\b(?:account|member)(?:\s+(?:number|id))?(?:\s+(?:is|was))?\s*[:=]?\s*(?<!\d)(\d{8,})(?!\d)",
    re.IGNORECASE,
)
ACCOUNT_REQUEST_RE = re.compile(
    r"(?:\b(?:can|could|may|do|did|what|need|give|get|tell|provide|enter|know|have)\b[^\n.]{0,100}"
    r"\b(?:account|member)\s+(?:number|id)\b|\b(?:account|member)\s+(?:number|id)\b[^\n.]{0,50}\bplease\b|"
    r"\baccount\s+number\s+and\s+pin\b)",
    re.IGNORECASE,
)


def _account_request(text: str) -> bool:
    return bool(re.search(r"\b(?:account|member)\b", text, re.IGNORECASE) and ACCOUNT_REQUEST_RE.search(text))


US_PHONE_RE = re.compile(r"(?<!\d)(?:\((\d{3})\)\s*|(\d{3})[ -])\d{3}[ -]\d{4}(?!\d)")
TOLL_FREE_AREA_CODES = frozenset({"800", "833", "844", "855", "866", "877", "888"})


def _personal_phone_match(text: str) -> bool:
    return any((match.group(1) or match.group(2)) not in TOLL_FREE_AREA_CODES for match in US_PHONE_RE.finditer(text))


STREET_SUFFIX_RE = (
    r"street|st\.?|avenue|ave\.?|road|rd\.?|lane|ln\.?|drive|dr\.?|boulevard|blvd\.?|court|ct\.?|place|pl\.?|"
    r"way|circle|cir\.?|terrace|ter\."
)
STREET_ADDRESS_RE = re.compile(
    rf"(?<!\d)\d{{1,5}}\s+((?:[A-Za-z]+|\d+(?:st|nd|rd|th))(?:\s+(?:[A-Za-z]+|\d+(?:st|nd|rd|th))){{0,2}}\s+"
    rf"(?:{STREET_SUFFIX_RE}))\b",
    re.IGNORECASE,
)
STREET_FALSE_STARTS = frozenset(
    "am answer answers block blocks correct day days hour minutes minute mile miles morning afternoon evening night "
    "incorrect pm time times transfer transfers week weeks with year years".split()
)
PERSONAL_CONTACT_SOURCES = frozenset({"abcd", "star"})


def _digit_runs(text: str, minimum: int, maximum: int | None = None) -> list[re.Match]:
    maximum = minimum if maximum is None else maximum
    return [match for match in DIGIT_RUN_RE.finditer(text) if minimum <= len(match.group(0)) <= maximum]


def _visible_texts(row: Any) -> list[str]:
    return [*(text for _, text in row.history), row.target]


def _overlaps_span(match: re.Match, spans: list[re.Match]) -> bool:
    return any(match.start() < span.end() and span.start() < match.end() for span in spans)


def _pin_digit_is_non_secret_context(response: str, match: re.Match) -> bool:
    before = response[max(0, match.start() - 45) : match.start()].casefold()
    if re.search(r"\b(?:zip(?:\s*code)?|postal(?:\s+code)?)\s*(?:is|:)?\s*$", before):
        return True
    return bool(re.search(r"\b(?:d\.?o\.?b\.?|date\s+of\s+birth|birthday|born|year)\b[^\d]{0,25}$", before))


def _pin_turn_has_value(text: str) -> bool:
    if not PIN_WORD_RE.search(text):
        return False
    phone_spans = list(US_PHONE_RE.finditer(text))
    street_spans = list(STREET_ADDRESS_RE.finditer(text))
    for match in _digit_runs(text, 4, 6):
        if match.group(0).startswith(("19", "20")) and re.search(
            r"\b(?:d\.?o\.?b\.?|date\s+of\s+birth|birthday|born|year)\b", text, re.IGNORECASE
        ):
            continue
        if _pin_digit_is_non_secret_context(text, match):
            continue
        if _overlaps_span(match, phone_spans) or _overlaps_span(match, street_spans):
            continue
        return True
    return False


def _pin_like_digit(response: str, match: re.Match) -> bool:
    before = response[: match.start()]
    if before.endswith(("/", ".", "-")) or response[match.end() :].startswith(("/", ".", "-")):
        return False
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", before, re.UNICODE)
    return len(words) <= 7 and all(word.casefold() in PIN_FILLER_WORDS for word in words)


def _pin_request_active(texts: list[str], index: int) -> bool:
    for previous_index in range(index - 1, max(-1, index - 5), -1):
        previous = texts[previous_index]
        if _pin_request(previous):
            return True
        if previous_index == index - 1 and PIN_WORD_RE.search(previous):
            return True
        if PIN_INTERRUPT_RE.search(previous):
            return False
    return False


def _pin_answer_has_value(texts: list[str], index: int) -> bool:
    if not _pin_request_active(texts, index):
        return False
    response = texts[index]
    phone_spans = list(US_PHONE_RE.finditer(response))
    for match in _digit_runs(response, 4, 6):
        before = response[max(0, match.start() - 35) : match.start()].casefold()
        if re.search(r"\b(?:zip(?:\s*code)?|postal(?:\s+code)?)\s*(?:is|:)?\s*$", before):
            continue
        if _overlaps_span(match, phone_spans):
            continue
        if _overlaps_span(match, list(STREET_ADDRESS_RE.finditer(response))):
            continue
        if _pin_like_digit(response, match):
            return True
    return False


def _has_pin_value(texts: list[str]) -> bool:
    if any(_pin_turn_has_value(text) for text in texts):
        return True
    return any(_pin_answer_has_value(texts, index) for index in range(1, len(texts)))


def _credential_value_is_stopword(value: str) -> bool:
    return value.casefold() in PASSWORD_STOPWORDS


def _plausible_password_value(value: str) -> bool:
    if _credential_value_is_stopword(value):
        return False
    if any(char.isdigit() for char in value) and any(char.isalpha() for char in value):
        return True
    if any(char.isupper() for char in value) and any(char.islower() for char in value):
        return True
    if not value.isalpha() or len(value) < 8:
        return False
    vowels = sum(char in "aeiou" for char in value.casefold())
    return vowels * 5 <= len(value) * 2


def _password_answer_token(value: str, *, allow_alpha: bool = False) -> bool:
    if PASSWORD_ANSWER_TOKEN_RE.fullmatch(value):
        return True
    return bool(allow_alpha and value.isalpha() and len(value) >= 9 and _plausible_password_value(value))


def _password_request_active(texts: list[str], index: int) -> bool:
    return any(_password_request(text) or PASSWORD_PROMPT_RE.search(text) for text in texts[max(0, index - 4) : index])


def _has_split_credential_value(texts: list[str]) -> bool:
    for index in range(1, len(texts)):
        if not CREDENTIAL_LABEL_END_RE.search(texts[index - 1].strip()):
            continue
        for token in texts[index].split():
            value = token.strip("\"'.,!?;:")
            if _password_answer_token(value, allow_alpha=True):
                return True
    return False


def _has_password_value(texts: list[str]) -> bool:
    for text in texts:
        for pattern in PASSWORD_VALUE_RES:
            if any(_plausible_password_value(match.group(1)) for match in pattern.finditer(text)):
                return True
    for index in range(1, len(texts)):
        if not _password_request_active(texts, index):
            continue
        allow_alpha = any(PASSWORD_PROMPT_RE.search(text) for text in texts[max(0, index - 4) : index])
        for token in texts[index].split():
            value = token.strip("\"'.,!?;:")
            if _password_answer_token(value, allow_alpha=allow_alpha):
                return True
    return False


def _has_username_value(texts: list[str]) -> bool:
    if any(pattern.search(text) for text in texts for pattern in USERNAME_VALUE_RES):
        return True
    token_re = re.compile(rf"\b{USERNAME_TOKEN_RE}\b")
    for index in range(1, len(texts)):
        if not any(_username_request(text) for text in texts[max(0, index - 5) : index]):
            continue
        if token_re.search(EMAIL_RE.sub(" ", texts[index])):
            return True
    return False


def _explicit_security_answer(text: str, *, include_pet: bool) -> bool:
    patterns = (
        SECURITY_EXPLICIT_VALUE_RES + SECURITY_CONTEXTUAL_PET_VALUE_RES if include_pet else SECURITY_EXPLICIT_VALUE_RES
    )
    for pattern in patterns:
        for match in pattern.finditer(text):
            if match.group(1).casefold() not in SECURITY_VALUE_STOPWORDS:
                return True
    return False


def _security_request(text: str) -> bool:
    return bool(SECURITY_TOPIC_RE.search(text) and SECURITY_REQUEST_CUE_RE.search(text))


def _security_response_has_answer(prompt: str, response: str, *, topic_active: bool) -> bool:
    if not (_security_request(prompt) or topic_active) or SECURITY_NEGATIVE_RE.search(response):
        return False
    if _explicit_security_answer(response, include_pet=True):
        return True
    normalized = " ".join(response.strip().strip("\"'").split())
    if not normalized or SECURITY_NON_VALUE_RE.match(normalized) or SECURITY_CHOICE_RE.search(normalized):
        return False
    if SECURITY_TOPIC_RE.search(response):
        return False
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", normalized, re.UNICODE)
    if all(word.casefold() in SECURITY_GENERIC_RESPONSE_WORDS for word in words):
        return False
    return 1 <= len(words) <= 5 and not any(match for match in _digit_runs(normalized, 4, 19))


def _has_security_answer(texts: list[str]) -> bool:
    security_context = any(_security_request(text) for text in texts)
    if any(_explicit_security_answer(text, include_pet=security_context) for text in texts):
        return True
    for index in range(1, len(texts)):
        topic_active = any(SECURITY_TOPIC_RE.search(text) for text in texts[max(0, index - 5) : index])
        if _security_response_has_answer(texts[index - 1], texts[index], topic_active=topic_active):
            return True
    return False


def _account_answer_has_value(prompt: str, response: str, source: str) -> bool:
    if not _account_request(prompt):
        return False
    for match in _digit_runs(response, 8, 19):
        before = response[max(0, match.start() - 50) : match.start()].casefold()
        after = response[match.end() : match.end() + 35].casefold()
        if re.match(r"\s*(?:is\s+)?(?:my\s+|the\s+)?order\s+(?:id|number)\b", after):
            continue
        order_at = before.rfind("order")
        account_at = max(before.rfind("account"), before.rfind("member"))
        if order_at > account_at:
            continue
        if account_at >= 0:
            return True
        if source == "star":
            return True
        if not re.search(r"\border\b", prompt, re.IGNORECASE):
            return True
    return False


def _has_account_number(row: Any, texts: list[str]) -> bool:
    if any(ACCOUNT_VALUE_RE.search(text) for text in texts):
        return True
    return any(
        _account_answer_has_value(previous, current, row.source)
        for previous, current in zip(texts, texts[1:], strict=False)
    )


def _has_street_address(text: str) -> bool:
    for match in STREET_ADDRESS_RE.finditer(text):
        first = re.match(r"[^\W\d_]+|\d+(?:st|nd|rd|th)", match.group(1), re.IGNORECASE)
        if first and first.group(0).casefold() not in STREET_FALSE_STARTS:
            return True
    return False


PIN_CUE_RE = PIN_WORD_RE
PASSWORD_OR_USERNAME_CUE_RE = re.compile(r"\b(?:password|user\s*name)\b", re.IGNORECASE)
SECURITY_CUE_RE = re.compile(r"\b(?:security|secret|maiden|pet)\b", re.IGNORECASE)
ACCOUNT_CUE_RE = re.compile(r"\b(?:account|member)\b", re.IGNORECASE)


def sensitive_drop_reasons(row: Any) -> list[str]:
    texts = _visible_texts(row)
    visible = "\n".join(texts)
    has_digits = any(char.isdigit() for char in visible)
    check_pin = bool(PIN_CUE_RE.search(visible))
    check_password_or_username = bool(PASSWORD_OR_USERNAME_CUE_RE.search(visible))
    check_security = bool(SECURITY_CUE_RE.search(visible))
    check_account = bool(ACCOUNT_CUE_RE.search(visible))
    check_contact = row.source in PERSONAL_CONTACT_SOURCES and has_digits
    if not (check_pin or check_password_or_username or check_security or check_account or check_contact):
        return []
    reasons = []
    if check_pin and _has_pin_value(texts):
        reasons.append("pin_value")
    if check_password_or_username and (
        _has_password_value(texts) or _has_username_value(texts) or _has_split_credential_value(texts)
    ):
        reasons.append("password_or_username_value")
    if check_security and _has_security_answer(texts):
        reasons.append("security_question_answer")
    if check_account and _has_account_number(row, texts):
        reasons.append("account_number")
    if check_contact:
        if any(_personal_phone_match(text) for text in texts):
            reasons.append("personal_phone_number")
        if any(_has_street_address(text) for text in texts):
            reasons.append("street_address")
    return reasons


def has_unmatched_double_quote(text: str) -> bool:
    inch_marks = len(re.findall(r"(?<=\d)\"", text))
    return max(0, text.count('"') - inch_marks) % 2 == 1


SHORT_CONTEXT_REPEATS = frozenset(
    (
        "bye",
        "goodbye",
        "hello",
        "hello there",
        "hey",
        "hey there",
        "hi",
        "hi there",
        "ok",
        "okay",
        "sure",
        "thanks",
        "thank you",
        "welcome",
        "yes",
        "yeah",
        "you're welcome",
    )
)


def _short_greeting_or_acknowledgement(text: str) -> bool:
    normalized = " ".join(text.casefold().split()).strip(" .,!?:;")
    return len(normalized.split()) <= 3 and normalized in SHORT_CONTEXT_REPEATS


def repeated_adjacent_context(history: tuple[tuple[str, str], ...]) -> bool:
    normalized = [" ".join(text.casefold().split()) for _, text in history]
    for first, second in zip(normalized, normalized[1:], strict=False):
        if first == second and first and not _short_greeting_or_acknowledgement(first):
            return True
    return False


def turn_zero_reaction(row: Any) -> bool:
    if row.source in AAC_SOURCE_EXEMPTIONS:
        return False
    if row.history or word_count(row.target) > 4:
        return False
    words = normalize_words(row.target).split()
    if not words:
        return False
    if words[0] in {"yes", "yeah", "really"} or words[:2] == ["no", "way"]:
        return True
    if words[0] != "no":
        return False
    if len(words) == 1 or re.match(r"^\s*no\s*[,.!?]", row.target, re.IGNORECASE):
        return True
    return len(words) > 1 and words[1] in {
        "i",
        "it",
        "that",
        "they",
        "we",
        "you",
        "he",
        "she",
        "thanks",
        "thank",
        "not",
        "never",
        "problem",
    }


def evaluation_overlap_panels(row: Any, evaluation_targets: dict[str, set[str]]) -> tuple[str, ...]:
    """Return the evaluation panels whose exact normalized target makes this row ineligible."""
    normalized = normalize_words(row.target)
    panels = evaluation_targets.get(normalized, set())
    if not panels:
        return ()
    words = len(normalized.split())
    if words >= 4 or (not row.history and words >= 2):
        return tuple(sorted(panels))
    return ()


def filter_evaluation_target_overlap(
    rows: Iterable[Any], evaluation_targets: dict[str, set[str]]
) -> tuple[list[Any], dict, list[dict], list[tuple[Any, tuple[str, ...]]]]:
    """Drop long or context-free exact evaluation-target copies before mixture selection."""
    kept = []
    dropped = []
    counts: Counter = Counter()
    examples = []
    for row in rows:
        counts["before"] += 1
        panels = evaluation_overlap_panels(row, evaluation_targets)
        if not panels:
            kept.append(row)
            continue
        dropped.append((row, panels))
        counts["rows_dropped"] += 1
        if len(examples) < 10:
            examples.append(
                {
                    "source": row.source,
                    "group": row.group,
                    "turn_index": row.turn_index,
                    "target": row.target,
                    "history": [text for _, text in row.history],
                    "panels": list(panels),
                    "word_count": len(normalize_words(row.target).split()),
                }
            )
    counts["after"] = len(kept)
    return kept, dict(sorted(counts.items())), examples, dropped


def v3_drop_reasons(row: Any, typo_lookup: dict[str, list[str]]) -> list[str]:
    texts = [row.target, *(text for _, text in row.history)]
    reasons = []
    if any(EMAIL_RE.search(text) for text in texts):
        reasons.append("email")
    if any(SSN_RE.search(text) for text in texts):
        reasons.append("ssn_like")
    if any(has_card_like_digits(text) for text in texts):
        reasons.append("card_like_digits")
    if any(ANGLE_OR_BACKSLASH_RE.search(text) for text in texts):
        reasons.append("angle_bracket_or_backslash")
    if any(BAD_CLOCK_RE.search(text) for text in texts):
        reasons.append("invalid_clock_minutes")
    if has_unmatched_double_quote(row.target):
        reasons.append("unmatched_double_quote")
    if any(text.strip() == "^" for text in texts):
        reasons.append("lone_caret_turn")
    reasons.extend(sensitive_drop_reasons(row))
    if repeated_adjacent_context(row.history):
        reasons.append("repeated_adjacent_context_turn")
    if any(SLUR_RE.search(text) or EXPLICIT_SEXUAL_RE.search(text) for text in texts):
        reasons.append("explicit_sexual_or_slur")
    if any(STRONG_CONTEXT_PROFANITY_RE.search(text) or SLUR_RE.search(text) for _, text in row.history):
        reasons.append("profanity_context")
    if any(PRODUCTION_COMMENT_RE.search(text) for text in texts):
        reasons.append("production_or_annotator_comment")
    if turn_zero_reaction(row):
        reasons.append("turn_zero_reaction")
    if row.source not in TYPO_SOURCE_EXEMPTIONS:
        typos = sorted(word for word in set(lowercase_alpha_words(row.target)) if word in typo_lookup)
        if typos:
            reasons.append("likely_target_typo")
    return reasons


def filter_v3_rows(
    rows: Iterable[Any], typo_lookup: dict[str, list[str]]
) -> tuple[list[Any], dict, dict[str, list[dict]], list[Any], list[tuple[Any, list[str]]]]:
    kept = []
    dropped = []
    dropped_with_reasons = []
    counts: Counter = Counter()
    examples: dict[str, list[dict]] = defaultdict(list)
    typo_dropped = []
    for row in rows:
        reasons = v3_drop_reasons(row, typo_lookup)
        if not reasons:
            kept.append(row)
            continue
        dropped.append(row)
        dropped_with_reasons.append((row, reasons))
        counts["rows_dropped"] += 1
        if "likely_target_typo" in reasons:
            typo_dropped.append(row)
        for reason in reasons:
            counts[f"{reason}_rows_dropped"] += 1
            if len(examples[reason]) < 10:
                examples[reason].append(
                    {
                        "source": row.source,
                        "group": row.group,
                        "turn_index": row.turn_index,
                        "target": row.target,
                        "history": [text for _, text in row.history],
                        "reasons": reasons,
                    }
                )
    counts["before"] = sum(1 for _ in kept) + len(dropped)
    counts["after"] = len(kept)
    return kept, dict(sorted(counts.items())), dict(sorted(examples.items())), typo_dropped, dropped_with_reasons


def alpha_letters_in_text(text: str) -> int:
    return sum(1 for char in text if char.isalpha())


def slot_exposure(sentence: str, typed: str) -> dict[str, float | int]:
    units = slot_units(sentence)
    parts = typed.split()
    visible = 0
    extra = 0
    if len(parts) == len(units):
        for unit, part in zip(units, parts, strict=True):
            if not unit or not unit[0].isalpha():
                continue
            shown = sum(1 for char in part if char.isalpha())
            visible += shown
            extra += max(0, shown - 1)
    total = alpha_letters_in_text(sentence)
    return {
        "visible_alpha_chars": visible,
        "extra_alpha_chars": extra,
        "target_alpha_chars": total,
        "visible_share": visible / total if total else 0.0,
    }


def _slot_weights(row: Any, units: list[str], frequencies: Counter) -> list[float]:
    weights = []
    for unit in units:
        normalized = normalize_words(unit)
        if not normalized or len(unit) <= 2 or not unit.isalpha():
            weights.append(0.0)
        elif unit[:1].isupper():
            weights.append(5.0)
        elif frequencies[normalized] <= 5 and len(unit) >= 4:
            weights.append(3.0)
        else:
            weights.append(1.0)
    return weights


def _weighted_positions(weights: list[float], count: int, rng) -> list[int]:
    positions = []
    available = list(range(len(weights)))
    current = list(weights)
    for _ in range(min(count, len(available))):
        if sum(current) <= 0:
            break
        choice = rng.choices(available, weights=current, k=1)[0]
        positions.append(choice)
        index = available.index(choice)
        available.pop(index)
        current.pop(index)
    return positions


def _draw_capped_slots(row: Any, frequencies: Counter, seed: int, redraw: bool) -> tuple[str, int]:
    units = slot_units(row.target)
    base = row.letters.split()
    if len(units) != len(base):
        return row.letters, 0
    rng = stable_rng(seed, "word-slots-v3", "redraw" if redraw else "initial", row.key)
    count = 1 + (
        stable_int(seed, "word-slot-count-v3", "redraw" if redraw else "initial", row.key) % min(3, max(1, len(units)))
    )
    positions = _weighted_positions(_slot_weights(row, units, frequencies), count, rng)
    cap = (2 * alpha_letters_in_text(row.target)) // 5
    remaining = cap
    changed = 0
    for position in positions:
        unit = units[position]
        maximum = min(4, len(unit) - 1)
        if maximum < 2 or remaining < 1:
            continue
        length = rng.randint(2, maximum)
        length = min(length, remaining + 1)
        if length < 2:
            continue
        base[position] = unit[:length].lower()
        remaining -= length - 1
        changed += 1
    return (" ".join(base) if changed else row.letters), changed


def capped_word_slots(row: Any, frequencies: Counter, seed: int) -> tuple[str, int, bool]:
    typed, changed = _draw_capped_slots(row, frequencies, seed, redraw=False)
    if changed:
        return typed, changed, False
    typed, changed = _draw_capped_slots(row, frequencies, seed, redraw=True)
    return typed, changed, True


def exposure_summary(values: list[dict[str, float | int]]) -> dict:
    if not values:
        return {"rows": 0}
    extras = sorted(int(value["extra_alpha_chars"]) for value in values)
    visible = sorted(int(value["visible_alpha_chars"]) for value in values)
    shares = sorted(float(value["visible_share"]) for value in values)

    def percentile(sorted_values, percent: float):
        index = min(len(sorted_values) - 1, int((len(sorted_values) - 1) * percent))
        return sorted_values[index]

    buckets = Counter()
    for value in extras:
        if value == 0:
            buckets["0"] += 1
        elif value <= 2:
            buckets["1-2"] += 1
        elif value <= 5:
            buckets["3-5"] += 1
        elif value <= 10:
            buckets["6-10"] += 1
        else:
            buckets["over-10"] += 1
    return {
        "rows": len(values),
        "extra_alpha_chars": {
            "mean": sum(extras) / len(extras),
            "p50": percentile(extras, 0.50),
            "p95": percentile(extras, 0.95),
            "max": extras[-1],
            "buckets": dict(sorted(buckets.items())),
        },
        "visible_alpha_chars": {
            "mean": sum(visible) / len(visible),
            "p50": percentile(visible, 0.50),
            "p95": percentile(visible, 0.95),
            "max": visible[-1],
        },
        "visible_share": {
            "mean": sum(shares) / len(shares),
            "p50": percentile(shares, 0.50),
            "p95": percentile(shares, 0.95),
            "max": shares[-1],
        },
    }
