"""Randomized keyboard-versus-app self-timing harness for one entrant."""

# ruff: noqa: T201
import argparse
import json
import random
import secrets
import statistics
import sys
import termios
import time
import tty
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from competition.initials.evaluation.jsonl import sha256_file, write_json, write_jsonl
from competition.initials.evaluation.prospective import normalized

MESSAGES = [
    "I need some help please",
    "Can you say that again",
    "I would like some water",
    "Please open the window",
    "I am too cold right now",
    "Can we take a break",
    "I need to use the bathroom",
    "Please call my sister",
    "I am ready to go",
    "Can you help me sit up",
    "I want to listen to music",
    "Please turn the light off",
    "I need my medication soon",
    "Can you bring my charger",
    "I have a question for you",
    "Please wait a moment",
    "I am feeling much better",
    "Can you write that down",
    "I want to go outside",
    "Thank you for helping me",
]
METHODS = ("keyboard", "app")


def request_json(path_url: str, body: dict[str, Any] | None = None, timeout: float = 5.0) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        path_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as error:
        raise RuntimeError(f"app request failed for {path_url}: {error}") from error
    if not isinstance(value, dict) or not value.get("ok"):
        raise RuntimeError(f"app request was not successful for {path_url}: {value}")
    return value


def api_url(base: str, path: str) -> str:
    return base.rstrip("/") + path


def make_schedule(messages: list[str], seed: int) -> list[dict[str, Any]]:
    if len(messages) < 2:
        raise ValueError("the timing harness needs at least two messages")
    rng = random.Random(seed)
    first_pass = list(messages)
    second_pass = list(messages)
    rng.shuffle(first_pass)
    rng.shuffle(second_pass)
    keyboard_first = set(rng.sample(messages, len(messages) // 2))
    trials = []
    for pass_index, ordering in enumerate((first_pass, second_pass), 1):
        for position, message in enumerate(ordering, 1):
            first_method = "keyboard" if message in keyboard_first else "app"
            method = first_method if pass_index == 1 else ("app" if first_method == "keyboard" else "keyboard")
            trials.append(
                {
                    "trial_index": len(trials),
                    "pass": pass_index,
                    "pass_position": position,
                    "message_id": f"m{messages.index(message) + 1:02d}",
                    "message": message,
                    "method": method,
                    "first_method": first_method,
                }
            )
    return trials


def capture_keyboard(message: str) -> dict[str, Any]:
    print("\nType the message with the normal keyboard. Correct mistakes as you normally would.")
    print("Press Enter only when the message is finished; that Enter is the utterance boundary.")
    print(f"MESSAGE: {message}")
    print("> ", end="", flush=True)
    start = time.monotonic()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    typed = ""
    actions = 0
    try:
        tty.setcbreak(fd)
        while True:
            char = sys.stdin.read(1)
            if char in {"\r", "\n"}:
                actions += 1
                end = time.monotonic()
                print()
                break
            if char == "\x03":
                raise KeyboardInterrupt
            if char in {"\x7f", "\b"}:
                actions += 1
                if typed:
                    typed = typed[:-1]
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            if char == "\x1b":
                continue
            typed += char
            actions += 1
            sys.stdout.write(char)
            sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return {
        "seconds": end - start,
        "utterance": typed,
        "actions": actions,
        "list_reads": 0,
        "suggestion_words_read": 0,
        "exact": normalized(typed) == normalized(message),
        "start_monotonic": start,
        "end_monotonic": end,
    }


def speech_count(state: dict[str, Any]) -> int:
    return len((state.get("speech") or {}).get("events") or [])


def capture_app(message: str, app_url: str, timeout: float = 180.0) -> dict[str, Any]:
    print("\nUse the AAC app in its browser window. Produce the message exactly, then press Speak in the app.")
    input("Press Enter here when you are ready; the target will appear and timing will start immediately.")
    request_json(api_url(app_url, "/api/reset"), {})
    baseline_state = request_json(api_url(app_url, "/api/state"))["state"]
    baseline = speech_count(baseline_state)
    request_json(api_url(app_url, "/api/timing/reset"), {})
    print(f"MESSAGE: {message}", flush=True)
    print("APP TIMING STARTED NOW. Use the app.", flush=True)
    start = time.monotonic()
    deadline = start + timeout
    speech = None
    while time.monotonic() < deadline:
        state = request_json(api_url(app_url, "/api/state"), timeout=2.0)["state"]
        events = (state.get("speech") or {}).get("events") or []
        if len(events) > baseline:
            speech = events[-1]
            end = time.monotonic()
            break
        time.sleep(0.08)
    if speech is None:
        raise TimeoutError(f"no app speech event within {timeout:.0f} seconds")
    timing = request_json(api_url(app_url, "/api/timing"), timeout=2.0)["timing"]
    events = list(timing.get("events") or [])
    key_actions = sum(event.get("kind") == "key" for event in events)
    button_actions = sum(event.get("kind") == "button" for event in events)
    list_events = [event for event in events if event.get("kind") == "list_shown"]
    utterance = str(speech.get("text", ""))
    return {
        "seconds": end - start,
        "utterance": utterance,
        "actions": key_actions + button_actions,
        "key_actions": key_actions,
        "button_actions": button_actions,
        "list_reads": len(list_events),
        "suggestion_words_read": sum(int((event.get("details") or {}).get("words", 0)) for event in list_events),
        "exact": normalized(utterance) == normalized(message),
        "timing_events": events,
        "start_monotonic": start,
        "end_monotonic": end,
    }


def summarize_trials(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output = {"trials": len(rows), "methods": {}}
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        def values(field: str, selected: list[dict[str, Any]] = selected) -> list[float]:
            return [float(row[field]) for row in selected]
        output["methods"][method] = {
            "trials": len(selected),
            "seconds": {
                "mean": statistics.fmean(values("seconds")) if selected else 0.0,
                "median": statistics.median(values("seconds")) if selected else 0.0,
            },
            "actions": {"mean": statistics.fmean(values("actions")) if selected else 0.0},
            "list_reads": {"mean": statistics.fmean(values("list_reads")) if selected else 0.0},
            "suggestion_words_read": {"mean": statistics.fmean(values("suggestion_words_read")) if selected else 0.0},
            "exact": {"hits": sum(bool(row["exact"]) for row in selected), "items": len(selected)},
        }
    return output


def run_session(args: argparse.Namespace) -> dict[str, Any]:
    trials = make_schedule(list(MESSAGES), args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print("Engineering self-timing only. This is not a clinical evaluation and not efficacy evidence.")
    print(f"participant={args.participant} seed={args.seed} trials={len(trials)}")
    input("Press Enter when you are ready to begin.")
    for trial in trials:
        print(f"\nTrial {len(rows) + 1}/{len(trials)}: {trial['method']}")
        if trial["method"] == "keyboard":
            result = capture_keyboard(trial["message"])
        else:
            result = capture_app(trial["message"], args.app_url, timeout=args.trial_timeout)
        row = {
            **trial,
            **result,
            "prompt_words": len(str(trial["message"]).split()),
            "recorded_at": time.time(),
        }
        rows.append(row)
        print(
            f"recorded seconds={row['seconds']:.2f} actions={row['actions']} "
            f"list_reads={row['list_reads']} exact={row['exact']}"
        )
    rows_path = output_dir / "self-timing-trials.jsonl"
    write_jsonl(rows_path, rows)
    summary = summarize_trials(rows)
    summary.update(
        {
            "schema": 1,
            "kind": "aac-self-timing-engineering-evidence",
            "evidence_label": "engineering evidence from one entrant; not clinical evidence and not a claim about AAC users",
            "participant": args.participant,
            "seed": args.seed,
            "messages": list(MESSAGES),
            "rows_file": {"path": str(rows_path), "sha256": sha256_file(rows_path)},
            "action_definition": "keyboard keypresses including corrections and Enter; app letter/draft keypresses plus button presses reported by the local app",
            "list_read_definition": "a non-empty app suggestion slate exposure; it is a display-exposure proxy, not proof that the entrant read every word",
            "words_read_definition": "words present in exposed suggestion slates; prompt words are recorded separately",
        }
    )
    write_json(output_dir / "self-timing-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-url", default="http://127.0.0.1:8765")
    parser.add_argument("--participant", default="entrant")
    parser.add_argument("--seed", type=int, default=None, help="randomization seed; default is generated locally and recorded in the output")
    parser.add_argument("--output-dir", type=Path, default=Path("results/self-timing"))
    parser.add_argument("--trial-timeout", type=float, default=180.0)
    parser.add_argument("--print-schedule", action="store_true")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = secrets.randbelow(2**31)
    if args.print_schedule:
        print(json.dumps(make_schedule(list(MESSAGES), args.seed), indent=2))
        return
    summary = run_session(args)
    for method in METHODS:
        data = summary["methods"][method]
        print(
            f"{method}: mean_seconds={data['seconds']['mean']:.2f} mean_actions={data['actions']['mean']:.1f} "
            f"exact={data['exact']['hits']}/{data['exact']['items']}"
        )
    print(f"wrote {args.output_dir / 'self-timing-summary.json'}")


if __name__ == "__main__":
    main()
