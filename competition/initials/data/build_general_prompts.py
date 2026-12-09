"""Build the fixed general-skills check with gold answers and constraints."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from competition.initials.data.noise import stable_shuffle

# These items ask about AI products or helper roles.
EXCLUDED_SOURCE_ITEMS = (
    "gsm8k-test-268",
    "gsm8k-test-783",
    "gsm8k-test-837",
    "gsm8k-test-1306",
    "ifeval-3281",
)
QASC_REVISION = "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
INSTRUCTION_ROWS = 300
LEGACY_INSTRUCTION_ROWS = 100
ARITHMETIC_NUMERIC_ROWS = 400
ARITHMETIC_FREE_ROWS = 200
LEGACY_ARITHMETIC_NUMERIC_ROWS = 100
LEGACY_ARITHMETIC_FREE_ROWS = 50
KNOWLEDGE_ROWS = 400


def canonical(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(canonical(row) + "\n" for row in rows).encode("utf-8")
    path.write_bytes(payload)
    return {"path": path.name, "rows": len(rows), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.write_text(payload, encoding="utf-8")


def acceptable(text: str, source_item: str) -> bool:
    return 10 <= len(text) <= 3000 and source_item not in EXCLUDED_SOURCE_ITEMS


def clean_prompt(text: object) -> str:
    lines = str(text).replace("\r\n", "\n").replace("\r", "\n").splitlines()
    return "\n".join(" ".join(line.split()) for line in lines).strip()


def gold_number(answer: str) -> str:
    tail = answer.rsplit("####", 1)[-1].strip().replace(",", "")
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", tail)
    if not match:
        raise ValueError(f"GSM8K answer has no final number: {answer!r}")
    return match.group(0)


def read_gsm8k(path: Path, seed: int) -> list[dict[str, Any]]:
    rows = list(enumerate(pq.read_table(path, columns=["question", "answer"]).to_pylist()))
    rows = stable_shuffle(seed, rows, "gsm8k-test-general")
    selected = []
    for index, row in rows:
        question = " ".join(str(row["question"]).split())
        source_item = f"gsm8k-test-{index}"
        if not acceptable(question, source_item):
            continue
        answer = gold_number(str(row["answer"]))
        selected.append(
            {
                "prompt": question + "\n\nAnswer with only the final number.",
                "answer": answer,
                "scoring": "numeric",
                "source_item": source_item,
                "variant": "numeric-only",
            }
        )
        if len(selected) == ARITHMETIC_NUMERIC_ROWS:
            break
    if len(selected) < ARITHMETIC_NUMERIC_ROWS:
        raise RuntimeError("not enough usable GSM8K rows")
    variants = []
    for row in selected[:ARITHMETIC_FREE_ROWS]:
        prompt = row["prompt"].removesuffix("\n\nAnswer with only the final number.")
        variants.append(
            {
                "prompt": prompt,
                "answer": row["answer"],
                "scoring": "last_numeric",
                "source_item": row["source_item"],
                "variant": "free-response",
            }
        )
    # The first 150 rows keep the original ids; all added rows are appended after them.
    return [
        *selected[:LEGACY_ARITHMETIC_NUMERIC_ROWS],
        *variants[:LEGACY_ARITHMETIC_FREE_ROWS],
        *selected[LEGACY_ARITHMETIC_NUMERIC_ROWS:],
        *variants[LEGACY_ARITHMETIC_FREE_ROWS:],
    ]


def read_qasc(path: Path, seed: int) -> list[dict[str, Any]]:
    rows = stable_shuffle(seed, pq.read_table(path).to_pylist(), "qasc-validation-general")
    selected = []
    for row in rows:
        choices = row["choices"]
        labels = list(choices["label"])
        texts = list(choices["text"])
        key = str(row["answerKey"])
        if key not in labels:
            continue
        answer = clean_prompt(texts[labels.index(key)])
        question = clean_prompt(row["question"])
        source_item = f"qasc-validation-{row['id']}"
        if not answer or not acceptable(question, source_item) or not acceptable(answer, source_item):
            continue
        options = " ".join(f"({label}) {text}" for label, text in zip(labels, texts, strict=True))
        prompt = f"{question}\n\nChoices: {options}\n\nAnswer with only the correct choice text."
        selected.append(
            {
                "prompt": prompt,
                "answer": answer,
                "scoring": "containment",
                "source_item": source_item,
            }
        )
        if len(selected) == KNOWLEDGE_ROWS:
            return selected
    raise RuntimeError("not enough usable QASC rows")


def _kwargs(item: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if value is not None}


def ifeval_checks(instruction_ids: list[str], kwargs: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    checks = []
    supported = {
        "punctuation:no_comma",
        "length_constraints:number_words",
        "keywords:existence",
        "keywords:forbidden_words",
        "keywords:frequency",
        "keywords:letter_frequency",
        "detectable_format:number_bullet_lists",
        "length_constraints:number_paragraphs",
        "change_case:english_lowercase",
        "change_case:english_capital",
        "change_case:capital_word_frequency",
        "startend:end_checker",
        "detectable_format:number_highlighted_sections",
        "detectable_format:multiple_sections",
        "startend:quotation",
    }
    for instruction, values in zip(instruction_ids, kwargs, strict=True):
        if instruction not in supported:
            return None
        values = _kwargs(values)
        check = {"type": instruction, **values}
        required = {
            "length_constraints:number_words": {"relation", "num_words"},
            "keywords:existence": {"keywords"},
            "keywords:forbidden_words": {"forbidden_words"},
            "keywords:frequency": {"keyword", "frequency", "relation"},
            "keywords:letter_frequency": {"letter", "let_frequency", "let_relation"},
            "detectable_format:number_bullet_lists": {"num_bullets"},
            "length_constraints:number_paragraphs": {"num_paragraphs"},
            "change_case:capital_word_frequency": {"capital_frequency", "capital_relation"},
            "startend:end_checker": {"end_phrase"},
            "detectable_format:number_highlighted_sections": {"num_highlights"},
            "detectable_format:multiple_sections": {"section_spliter", "num_sections"},
        }.get(instruction, set())
        if not required.issubset(check):
            return None
        checks.append(check)
    return checks


def read_ifeval(path: Path, seed: int, rows_wanted: int = INSTRUCTION_ROWS) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        rows = stable_shuffle(seed, [json.loads(line) for line in handle], "ifeval-general")
    legacy = []
    additional = []
    for row in rows:
        prompt = clean_prompt(row["prompt"])
        instruction_ids = list(row["instruction_id_list"])
        checks = ifeval_checks(instruction_ids, list(row["kwargs"]))
        source_item = f"ifeval-{row['key']}"
        if checks is None or not acceptable(prompt, source_item):
            continue
        item = {
            "prompt": prompt,
            "answer": canonical({"checks": checks}),
            "scoring": "ifeval",
            "checks": checks,
            "source_item": source_item,
        }
        if len(legacy) < LEGACY_INSTRUCTION_ROWS and "startend:quotation" not in instruction_ids:
            legacy.append(item)
        else:
            additional.append(item)
    return [*legacy, *additional][:rows_wanted]


def choose(values: tuple[str, ...], index: int) -> str:
    return values[index % len(values)]


def date_variant(index: int) -> str:
    month = ("March", "April")[(index // 5) % 2]
    return f"{18 + index % 5} {month}"


TIMES = ("9:30 AM", "noon", "2:15 PM", "5:45 PM", "7:00 PM")
PEOPLE = ("Maya", "Jordan", "Sam", "Riley", "Alex")
PLACES = ("Leeds", "Boston", "Austin", "Portland", "Chicago")
EVENTS = ("a budget review", "a team check-in", "a dentist visit", "a project planning session", "a family dinner")
MESSAGES = (
    "the meeting moved",
    "I am running late",
    "the package arrived",
    "please call home",
    "the document is signed",
)
RESTAURANTS = ("Olive Grove", "River Cafe", "The Cedar Room", "Mesa Kitchen", "Juniper Grill")
RIDES = ("standard", "shared", "large", "accessible", "premium")
DESTINATIONS = ("the airport", "the station", "downtown", "the hospital", "the office")
REMINDERS = ("call the dentist", "water the plants", "pay the rent", "pick up medicine", "send the invoice")
NOTE_TITLES = ("shopping ideas", "meeting notes", "travel checklist", "repair contacts", "book ideas")
FOLDERS = ("personal", "work", "home", "shared", "archive")
NOTE_BODIES = (
    "confirm the booking",
    "compare two prices",
    "renew the prescription",
    "check the train time",
    "email the landlord",
    "print the tickets",
    "measure the window",
    "back up the photos",
    "return the library book",
    "update the packing list",
)
SONGS = ("River Song", "Morning Light", "Blue Train", "Northern Sky", "Silent Road")
ARTISTS = ("Ari Vale", "The Copper Pines", "Nadia Stone", "Grey Harbor", "June Rivers")
DEVICES = ("kitchen speaker", "living room speaker", "bedroom speaker", "headphones", "portable speaker")
GROCERIES = ("cartons of milk", "boxes of eggs", "loaves of bread", "bags of rice", "bottles of water")
LISTS = ("weekly", "shared", "party", "camping", "office")


def properties(fields: list[tuple[str, str]]) -> dict[str, Any]:
    types = {
        "string": "string",
        "integer": "integer",
        "number": "number",
        "boolean": "boolean",
        "array<string>": "array",
    }
    result = {}
    for name, kind in fields:
        item: dict[str, Any] = {"type": types[kind]}
        if kind == "array<string>":
            item["items"] = {"type": "string"}
        result[name] = item
    return result


def make_tool_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "create_calendar_event",
            "fields": [("title", "string"), ("date", "string"), ("time", "string"), ("attendees", "array<string>")],
            "values": lambda i: {
                "title": choose(EVENTS, i),
                "date": date_variant(i),
                "time": choose(TIMES, i + 2),
                "attendees": [choose(PEOPLE, i + 1)],
            },
            "request": lambda v: f"schedule {v['title']} with {v['attendees'][0]} on {v['date']} at {v['time']}",
        },
        {
            "name": "send_message",
            "fields": [("recipient", "string"), ("body", "string"), ("urgent", "boolean")],
            "values": lambda i: {"recipient": choose(PEOPLE, i), "body": choose(MESSAGES, i), "urgent": i % 2 == 0},
            "request": lambda v: f"send {v['recipient']} a message saying '{v['body']}'; urgent is {str(v['urgent']).lower()}",
        },
        {
            "name": "book_table",
            "fields": [("restaurant", "string"), ("people", "integer"), ("date", "string"), ("time", "string")],
            "values": lambda i: {
                "restaurant": choose(RESTAURANTS, i),
                "people": (2, 3, 4, 5, 6)[i % 5],
                "date": date_variant(i),
                "time": choose(TIMES, i),
            },
            "request": lambda v: f"book a table for {v['people']} at {v['restaurant']} on {v['date']} at {v['time']}",
        },
        {
            "name": "order_ride",
            "fields": [("pickup", "string"), ("destination", "string"), ("ride_type", "string")],
            "values": lambda i: {
                "pickup": f"{12 + i} Cedar Street in {choose(PLACES, i)}",
                "destination": choose(DESTINATIONS, i),
                "ride_type": choose(RIDES, i),
            },
            "request": lambda v: f"order a {v['ride_type']} ride from {v['pickup']} to {v['destination']}",
        },
        {
            "name": "set_reminder",
            "fields": [("text", "string"), ("date", "string"), ("time", "string")],
            "values": lambda i: {"text": choose(REMINDERS, i), "date": date_variant(i), "time": choose(TIMES, i + 1)},
            "request": lambda v: f"remind me to {v['text']} on {v['date']} at {v['time']}",
        },
        {
            "name": "create_note",
            "fields": [("title", "string"), ("body", "string"), ("folder", "string")],
            "values": lambda i: {
                "title": choose(NOTE_TITLES, i),
                "body": NOTE_BODIES[i],
                "folder": choose(FOLDERS, i),
            },
            "request": lambda v: f"create a note titled {v['title']} in the {v['folder']} folder with the text '{v['body']}'",
        },
        {
            "name": "search_flights",
            "fields": [("origin", "string"), ("destination", "string"), ("date", "string"), ("passengers", "integer")],
            "values": lambda i: {
                "origin": choose(PLACES, i),
                "destination": choose(PLACES, i + 2),
                "date": date_variant(i),
                "passengers": (1, 2, 1, 3, 2)[i % 5],
            },
            "request": lambda v: f"find flights from {v['origin']} to {v['destination']} on {v['date']} for {v['passengers']} passengers",
        },
        {
            "name": "play_music",
            "fields": [("artist", "string"), ("song", "string"), ("device", "string")],
            "values": lambda i: {
                "artist": choose(ARTISTS, i + i // 5),
                "song": choose(SONGS, i),
                "device": choose(DEVICES, i),
            },
            "request": lambda v: f"play {v['song']} by {v['artist']} on the {v['device']}",
        },
        {
            "name": "weather_lookup",
            "fields": [("place", "string"), ("date", "string"), ("units", "string")],
            "values": lambda i: {
                "place": choose(PLACES, i),
                "date": date_variant(i),
                "units": ("celsius", "fahrenheit")[i % 2],
            },
            "request": lambda v: f"what is the weather in {v['place']} on {v['date']} in {v['units']}",
        },
        {
            "name": "shopping_list",
            "fields": [("item", "string"), ("quantity", "number"), ("list_name", "string")],
            "values": lambda i: {
                "item": choose(GROCERIES, i),
                "quantity": (1, 2, 3, 4, 6)[(i + i // 5) % 5],
                "list_name": choose(LISTS, i),
            },
            "request": lambda v: f"add {v['quantity']} {v['item']} to the {v['list_name']} list",
        },
    ]


def signature(fields: list[tuple[str, str]]) -> str:
    return ", ".join(f"{name}: {kind}" for name, kind in fields)


def schema_for(spec: dict[str, Any]) -> dict[str, Any]:
    fields = spec["fields"]
    return {
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": f"Format and execute the {spec['name'].replace('_', ' ')} request.",
            "parameters": {
                "type": "object",
                "properties": properties(fields),
                "required": [name for name, _ in fields],
            },
        },
    }


def tool_rows() -> list[dict[str, Any]]:
    rows = []
    specs = make_tool_specs()
    for tool_index, spec in enumerate(specs):
        for variant in range(10):
            index = tool_index * 10 + variant
            values = spec["values"](variant)
            prompt = (
                "Format the arguments for this function as one JSON object. "
                f"Function: {spec['name']}({signature(spec['fields'])}). Request: {spec['request'](values)}. Return JSON only."
            )
            rows.append(
                {
                    "prompt": prompt,
                    "answer": canonical(values),
                    "scoring": "json",
                    "source_item": f"project-tool-{index:03d}",
                    "variant": "json-arguments",
                }
            )
    for tool_index, spec in enumerate(specs):
        for variant in range(3):
            values = spec["values"](variant)
            index = tool_index * 3 + variant
            rows.append(
                {
                    "prompt": spec["request"](values),
                    "answer": canonical({"name": spec["name"], "arguments": values}),
                    "scoring": "tool_call",
                    "tools": [schema_for(spec)],
                    "source_item": f"project-native-tool-{index:03d}",
                    "variant": "native-tool-call",
                }
            )
    return rows


def row(
    category: str, index: int, item: dict[str, Any], source: str, license_name: str, revision: str
) -> dict[str, Any]:
    value = {
        "id": f"general-{category}-{index:03d}",
        "category": category,
        "prompt": item["prompt"],
        "answer": item["answer"],
        "scoring": item["scoring"],
        "meta": {
            "source": source,
            "license": license_name,
            "source_revision": revision,
            "source_item": item["source_item"],
            "variant": item.get("variant", "standard"),
        },
    }
    for key in ("checks", "tools"):
        if key in item:
            value[key] = item[key]
    return value


def build(cache: Path, output: Path, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    general = cache / "raw" / "general"
    arithmetic = read_gsm8k(general / "gsm8k-test.parquet", seed)
    knowledge = read_qasc(general / "qasc-validation.parquet", seed)
    instructions = read_ifeval(general / "ifeval-input.jsonl", seed)
    tools = tool_rows()
    rows = []
    inputs = (
        ("arithmetic", arithmetic, "gsm8k", "MIT", GSM8K_REVISION),
        ("knowledge", knowledge, "qasc", "CC-BY-4.0", QASC_REVISION),
        ("instruction", instructions, "IFEval", "Apache-2.0", IFEVAL_REVISION),
        ("tool", tools, "project-written", "CC0-1.0", "1"),
    )
    counts = {}
    for category, source_rows, source, license_name, revision in inputs:
        counts[category] = len(source_rows)
        for index, item in enumerate(source_rows):
            rows.append(row(category, index, item, source, license_name, revision))
    output_info = write_jsonl(output, rows)
    manifest = {
        "schema": 1,
        "seed": seed,
        "counts": counts,
        "total_rows": len(rows),
        "output": output_info,
        "sources": {
            "gsm8k": {"license": "MIT", "revision": GSM8K_REVISION, "split": "test"},
            "qasc": {"license": "CC-BY-4.0", "revision": QASC_REVISION, "split": "validation"},
            "IFEval": {"license": "Apache-2.0", "revision": IFEVAL_REVISION, "split": "train"},
            "project-written": {"license": "CC0-1.0", "revision": "1"},
        },
    }
    manifest_path = output.with_name(output.stem + ".manifest.json")
    write_manifest(manifest_path, manifest)
    return rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fixed general-skills rows with gold checks")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("general_prompts.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows, manifest = build(args.cache, args.output, args.seed)
    for category in sorted(manifest["counts"]):
        print(f"{category} {manifest['counts'][category]}")
    print(f"total {len(rows)}")
    print(f"sha256 {manifest['output']['sha256']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
