"""Download, copy and hash-check evaluation inputs before any offline run."""

# ruff: noqa: T201
import argparse
import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any

from .jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from .panels import tm1_user2_rows, training_texts_from_files, turk_dialogue_rows


def _entries(document: dict[str, Any], source: Path) -> list[dict[str, Any]]:
    if isinstance(document.get("splits"), dict):
        entries = []
        for split, value in sorted(document["splits"].items()):
            if not isinstance(value, dict):
                raise ValueError(f"manifest split {split!r} must be an object")
            entries.append({**value, "split": split})
        return entries
    if isinstance(document.get("files"), list):
        entries = []
        for value in document["files"]:
            if not isinstance(value, dict) or not value.get("split"):
                raise ValueError("each files[] entry must be an object with a split field")
            entries.append(dict(value))
        return entries
    raise ValueError(f"{source} has neither a splits object nor a files list")


def _download(url: str, target: Path, expected_sha256: str) -> None:
    temporary = target.with_suffix(target.suffix + ".download")
    request = urllib.request.Request(url, headers={"User-Agent": "halo-evaluation-prepare/1.0"})
    with urllib.request.urlopen(request, timeout=120.0) as response, open(temporary, "wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    actual = sha256_file(temporary)
    if actual != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"hash mismatch for {url}: expected {expected_sha256}, got {actual}")
    os.replace(temporary, target)


def _copy_or_download(entry: dict[str, Any], target: Path, manifest_dir: Path) -> str:
    expected = str(entry.get("sha256", "")).lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError(f"split {entry.get('split')}: sha256 must be 64 lowercase hex characters")
    if target.is_file() and sha256_file(target) == expected:
        return "cached"
    if entry.get("path"):
        source = Path(str(entry["path"]))
        if not source.is_absolute():
            source = manifest_dir / source
        if not source.is_file():
            raise FileNotFoundError(f"split {entry.get('split')}: input file not found: {source}")
        if sha256_file(source) != expected:
            raise ValueError(f"split {entry.get('split')}: local input hash mismatch: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return "copied"
    if entry.get("url"):
        target.parent.mkdir(parents=True, exist_ok=True)
        _download(str(entry["url"]), target, expected)
        return "downloaded"
    raise ValueError(f"split {entry.get('split')}: entry needs a path or url")


def _validate_rows(path: Path) -> int:
    rows = read_jsonl(path)
    for index, row in enumerate(rows, 1):
        messages = row.get("messages")
        meta = row.get("meta")
        if not row.get("id") or not isinstance(messages, list) or len(messages) < 2 or not isinstance(meta, dict):
            raise ValueError(f"{path}:{index}: row does not follow the typing-row contract")
        if messages[0].get("role") != "user" or not messages[0].get("content"):
            raise ValueError(f"{path}:{index}: first message must be the user prompt")
        if messages[-1].get("role") != "assistant" or not messages[-1].get("content"):
            raise ValueError(f"{path}:{index}: last message must be the target sentence")
    return len(rows)


def prepare(
    manifest_path: Path, cache: Path, only_splits: set[str] | None = None, training_files: list[Path] | None = None
) -> dict[str, Any]:
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("manifest must be a JSON object")
    inputs_dir = cache / "inputs"
    splits: dict[str, Any] = {}
    actions: dict[str, str] = {}
    aliases = {"taskmaster1-test": "public-v1"}
    tm1_source: Path | None = None
    requested = set(only_splits or ())
    training_texts = training_texts_from_files(training_files) if training_files else set()
    for entry in _entries(document, manifest_path):
        split = str(entry["split"])
        if only_splits:
            dependency = bool({"tm1-paper", "tm1-user2"} & requested) and split == "taskmaster1-test"
            if split not in only_splits and aliases.get(split) not in only_splits and not dependency:
                continue
        elif split == "train" or split.startswith("pilot-"):
            continue
        source_split = split
        split = aliases.get(split, split)
        target = inputs_dir / f"{split}.jsonl"
        if entry.get("format") == "turk-dialogues":
            raw_target = cache / "sources" / "turk-dialogues.txt"
            action = _copy_or_download(entry, raw_target, manifest_path.parent)
            rows_out = turk_dialogue_rows(
                raw_target.read_text(encoding="utf-8"), str(entry.get("license", "")), training_texts
            )
            write_jsonl(target, rows_out)
        else:
            action = _copy_or_download(entry, target, manifest_path.parent)
        rows = _validate_rows(target)
        actual = sha256_file(target)
        splits[split] = {
            "path": str(target),
            "sha256": actual,
            "bytes": target.stat().st_size,
            "rows": rows,
            "license": str(entry.get("license", "")),
            "source": str(entry.get("url") or entry.get("path") or ""),
        }
        if entry.get("format"):
            splits[split]["format"] = str(entry["format"])
            splits[split]["source_sha256"] = sha256_file(cache / "sources" / "turk-dialogues.txt")
        actions[split] = action
        if source_split == "taskmaster1-test":
            tm1_source = target
    if tm1_source is not None and (only_splits is None or {"tm1-paper", "tm1-user2"} & requested):
        target = inputs_dir / "tm1-user2.jsonl"
        rows_out = tm1_user2_rows(read_jsonl(tm1_source))
        write_jsonl(target, rows_out)
        rows = _validate_rows(target)
        actual = sha256_file(target)
        splits["tm1-user2"] = {
            "path": str(target),
            "sha256": actual,
            "bytes": target.stat().st_size,
            "rows": rows,
            "license": "CC-BY-4.0",
            "source": str(tm1_source),
            "format": "tm1-user2",
            "source_sha256": sha256_file(tm1_source),
        }
        splits["tm1-paper"] = {**splits["tm1-user2"], "deprecated_alias_of": "tm1-user2"}
        actions["tm1-user2"] = "built"
        actions["tm1-paper"] = "alias"
        if (
            only_splits
            and {"tm1-paper", "tm1-user2"} & requested
            and "public-v1" not in requested
            and "taskmaster1-test" not in requested
        ):
            splits.pop("public-v1", None)
            actions.pop("public-v1", None)
    prepared_path = cache / "prepared.json"
    if prepared_path.is_file():
        existing = json.loads(prepared_path.read_text(encoding="utf-8"))
        for split, data in (existing.get("splits") or {}).items():
            if split in splits or not isinstance(data, dict):
                continue
            path = Path(str(data.get("path", "")))
            if path.is_file() and sha256_file(path) == data.get("sha256"):
                splits[split] = data
    prepared = {"schema": 1, "splits": splits}
    write_json(prepared_path, prepared)
    return {"prepared": prepared, "actions": actions}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare hash-checked offline evaluation inputs")
    parser.add_argument(
        "--manifest", required=True, type=Path, help="JSON manifest with split, path or url, and sha256"
    )
    parser.add_argument("--cache", required=True, type=Path, help="cache directory outside the repository")
    parser.add_argument("--split", action="append", dest="splits", help="prepare one split; repeatable")
    parser.add_argument("--training-file", type=Path, action="append", default=[])
    args = parser.parse_args()
    result = prepare(args.manifest, args.cache, set(args.splits) if args.splits else None, args.training_file)
    for split, data in sorted(result["prepared"]["splits"].items()):
        print(
            f"{split}: {data['rows']} rows sha256={data['sha256']} ({result['actions'].get(split, 'previously prepared')})"
        )
    print(f"wrote {args.cache / 'prepared.json'}")


if __name__ == "__main__":
    main()
