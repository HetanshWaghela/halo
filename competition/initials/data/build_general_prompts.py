"""Build the fixed general-skills prompt set."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from competition.initials.data.noise import stable_shuffle

BANNED = tuple(
    "".join(parts)
    for parts in (
        ("cl", "aude"),
        ("de", "vin"),
        ("g", "pt"),
        ("ge", "mini"),
        ("cod", "ex"),
        ("ag", "ent"),
        ("assist", "ant"),
    )
)
H4_REVISION = "fc50699d275ed86a072f1166f7390473176719fd"
QASC_REVISION = "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"


def acceptable(text: str) -> bool:
    lowered = text.lower()
    return 20 <= len(text) <= 1600 and not any(word in lowered for word in BANNED)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in rows
    )
    path.write_text(payload, encoding="utf-8")


def clean_prompt(text: object) -> str:
    lines = str(text).replace("\r\n", "\n").replace("\r", "\n").splitlines()
    return "\n".join(" ".join(line.split()) for line in lines).strip()


def read_h4_instructions(path: Path, seed: int) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    rows = stable_shuffle(seed, list(enumerate(rows)), "h4-instructions")
    selected = []
    for index, row in rows:
        prompt = clean_prompt(row.get("prompt", ""))
        if not acceptable(prompt):
            continue
        selected.append({"prompt": prompt, "source_item": f"h4-step3-{index}"})
        if len(selected) == 100:
            return selected
    raise RuntimeError("not enough usable instruction rows")


def read_qasc(path: Path, seed: int) -> list[dict]:
    table = pq.read_table(path, columns=["id", "question"])
    rows = stable_shuffle(seed, table.to_pylist(), "qasc-knowledge")
    selected = []
    for row in rows:
        question = clean_prompt(row["question"])
        if not acceptable(question):
            continue
        prompt = question + "\n\nAnswer briefly in one sentence or phrase."
        selected.append({"prompt": prompt, "source_item": f"qasc-train-{row['id']}"})
        if len(selected) == 100:
            return selected
    raise RuntimeError("not enough usable knowledge rows")


def read_gsm8k(path: Path, seed: int) -> list[dict]:
    table = pq.read_table(path, columns=["question"])
    rows = list(enumerate(table.to_pylist()))
    rows = stable_shuffle(seed, rows, "gsm8k-general")
    selected = []
    for index, row in rows:
        question = " ".join(str(row["question"]).split())
        if not acceptable(question):
            continue
        selected.append(
            {"prompt": question + "\n\nAnswer with only the final number.", "source_item": f"gsm8k-train-{index}"}
        )
        if len(selected) == 100:
            return selected
    raise RuntimeError("not enough usable arithmetic rows")


def tool_rows() -> list[dict]:
    def choose(values: tuple[str, ...], index: int) -> str:
        return values[index % len(values)]

    def date_variant(index: int) -> str:
        month = ("March", "April")[(index // 5) % 2]
        return f"{18 + index % 5} {month}"

    times = ("9:30 AM", "noon", "2:15 PM", "5:45 PM", "7:00 PM")
    people = ("Maya", "Jordan", "Sam", "Riley", "Alex")
    places = ("Leeds", "Boston", "Austin", "Portland", "Chicago")
    events = ("a budget review", "a team check-in", "a dentist visit", "a project planning session", "a family dinner")
    messages = (
        "the meeting moved",
        "I am running late",
        "the package arrived",
        "please call home",
        "the document is signed",
    )
    restaurants = ("Olive Grove", "River Cafe", "The Cedar Room", "Mesa Kitchen", "Juniper Grill")
    ride_types = ("standard", "shared", "large", "accessible", "premium")
    destinations = ("the airport", "the station", "downtown", "the hospital", "the office")
    reminders = ("call the dentist", "water the plants", "pay the rent", "pick up medicine", "send the invoice")
    note_titles = ("shopping ideas", "meeting notes", "travel checklist", "repair contacts", "book ideas")
    folders = ("personal", "work", "home", "shared", "archive")
    note_bodies = (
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
    songs = ("River Song", "Morning Light", "Blue Train", "Northern Sky", "Silent Road")
    artists = ("Ari Vale", "The Copper Pines", "Nadia Stone", "Grey Harbor", "June Rivers")
    devices = ("kitchen speaker", "living room speaker", "bedroom speaker", "headphones", "portable speaker")
    groceries = ("cartons of milk", "boxes of eggs", "loaves of bread", "bags of rice", "bottles of water")
    lists = ("weekly", "shared", "party", "camping", "office")
    specs = [
        (
            "create_calendar_event",
            "title: string, date: string, time: string, attendees: array<string>",
            lambda i: (
                f"schedule {choose(events, i)} with {choose(people, i + 1)} "
                f"on {date_variant(i)} at {choose(times, i + 2)}"
            ),
        ),
        (
            "send_message",
            "recipient: string, body: string, urgent: boolean",
            lambda i: (
                f"send {choose(people, i)} a message saying '{choose(messages, i)}'; "
                f"urgent is {str(i % 2 == 0).lower()}"
            ),
        ),
        (
            "book_table",
            "restaurant: string, people: integer, date: string, time: string",
            lambda i: (
                f"book a table for {(2, 3, 4, 5, 6)[i % 5]} at {choose(restaurants, i)} "
                f"on {date_variant(i)} at {choose(times, i)}"
            ),
        ),
        (
            "order_ride",
            "pickup: string, destination: string, ride_type: string",
            lambda i: (
                f"order a {choose(ride_types, i)} ride from {12 + i} Cedar Street in "
                f"{choose(places, i)} to {choose(destinations, i)}"
            ),
        ),
        (
            "set_reminder",
            "text: string, date: string, time: string",
            lambda i: (f"remind me to {choose(reminders, i)} on {date_variant(i)} at {choose(times, i + 1)}"),
        ),
        (
            "create_note",
            "title: string, body: string, folder: string",
            lambda i: (
                f"create a note titled {choose(note_titles, i)} in the {choose(folders, i)} "
                f"folder with the text '{note_bodies[i]}'"
            ),
        ),
        (
            "search_flights",
            "origin: string, destination: string, date: string, passengers: integer",
            lambda i: (
                f"find flights from {choose(places, i)} to {choose(places, i + 2)} "
                f"on {date_variant(i)} for {(1, 2, 1, 3, 2)[i % 5]} passengers"
            ),
        ),
        (
            "play_music",
            "artist: string, song: string, device: string",
            lambda i: (f"play {choose(songs, i)} by {choose(artists, i + i // 5)} on the {choose(devices, i)}"),
        ),
        (
            "weather_lookup",
            "place: string, date: string, units: string",
            lambda i: (
                f"what is the weather in {choose(places, i)} on {date_variant(i)} "
                f"in {('celsius', 'fahrenheit')[i % 2]}"
            ),
        ),
        (
            "shopping_list",
            "item: string, quantity: number, list_name: string",
            lambda i: (
                f"add {(1, 2, 3, 4, 6)[(i + i // 5) % 5]} {choose(groceries, i)} to the {choose(lists, i)} list"
            ),
        ),
    ]
    rows = []
    for tool_index, (name, signature, make_request) in enumerate(specs):
        for variant in range(10):
            index = tool_index * 10 + variant
            prompt = (
                "Format the arguments for this function as one JSON object. "
                f"Function: {name}({signature}). Request: {make_request(variant)}. Return JSON only."
            )
            rows.append({"prompt": prompt, "source_item": f"project-tool-{index:03d}"})
    return rows


def row(
    category: str,
    index: int,
    prompt: str,
    source: str,
    license_name: str,
    revision: str,
    source_item: str,
) -> dict:
    return {
        "id": f"general-{category}-{index:03d}",
        "category": category,
        "prompt": prompt,
        "answer": "",
        "meta": {
            "source": source,
            "license": license_name,
            "source_revision": revision,
            "source_item": source_item,
        },
    }


def build(cache: Path, output: Path, seed: int) -> list[dict]:
    general = cache / "raw" / "general"
    instructions = read_h4_instructions(general / "h4-step3-eval.jsonl", seed)
    knowledge = read_qasc(general / "qasc-train.parquet", seed)
    arithmetic = read_gsm8k(general / "gsm8k-train.parquet", seed)
    rows = []
    for category, source_rows, source, license_name, revision in (
        ("instruction", instructions, "h4-instruction-dataset", "Apache-2.0", H4_REVISION),
        ("knowledge", knowledge, "qasc", "CC-BY-4.0", QASC_REVISION),
        ("arithmetic", arithmetic, "gsm8k", "MIT", GSM8K_REVISION),
        ("tool", tool_rows(), "project-written", "CC0-1.0", "1"),
    ):
        for index, item in enumerate(source_rows):
            rows.append(row(category, index, item["prompt"], source, license_name, revision, item["source_item"]))
    write_jsonl(output, rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fixed general-skills prompts")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("general_prompts.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = build(args.cache, args.output, args.seed)
    counts: dict[str, int] = {}
    for item in rows:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    for category in sorted(counts):
        print(f"{category} {counts[category]}")
    print(f"total {len(rows)}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
