"""Build the exact frozen evaluation panel files for the v3 submission.

The generated files are checked into ``competition/initials/evaluation/frozen`` so the
public evaluation command needs no Modal volume, private cache or source archive download.
"""

import argparse
import shutil
from pathlib import Path
from typing import Any

from competition.initials.data.build_v2 import turk_dialogue_rows, uncorrected_turk_dialogue_path
from competition.initials.evaluation.jsonl import sha256_file, write_json, write_jsonl
from competition.initials.evaluation.panels import (
    corrected_turk_test_text,
    tm1_cai_rows_from_files,
    training_texts_from_files,
    turk_corrected_rows,
)

TURK_LICENSE = "CC-BY-4.0 site statement; packaged readme says CC-BY-ND-3.0"

CANONICAL_SHA256 = {
    "dev.jsonl": "d2bf50271e177e101aed2ab581abef921ae32c249ab4958b6ad69f6443431745",
    "tm1.jsonl": "5a79cf850f17bdd5c202230404ab8717895547427708022faa2e94413736074e",
    "tm3.jsonl": "302e996df77d89660915268a9dabad81158445414ba5a601dd007e94c82cee2c",
    "tm1-cai.jsonl": "a64e50ce31b7c7a003516d6f8db5f892b66d01d8496d70fbeecdbb8f0c3fb999",
    "turk.jsonl": "76c274128b26ed2f5e9d60ad571f2843f9112cae4ca80ba58c012280289ff2d8",
    "turk-corrected.jsonl": "5ad71d1dea54044d5767813de8c12431946ac6027a0bf015a2a8cc42b5c76e79",
}

DIRECT_PANELS = {
    "dev.jsonl": "dev.jsonl",
    "tm1.jsonl": "taskmaster1-test.jsonl",
    "tm3.jsonl": "taskmaster3-test.jsonl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, required=True, help="directory holding the v3 processed files")
    parser.add_argument("--raw-dir", type=Path, required=True, help="directory holding the raw source cache")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="directory that receives the frozen panel files"
    )
    parser.add_argument(
        "--no-verify-canonical",
        action="store_true",
        help="write the files without requiring the frozen v3 SHA-256 pins",
    )
    return parser.parse_args()


def count_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def copy_direct_panels(processed_dir: Path, output_dir: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    for output_name, input_name in DIRECT_PANELS.items():
        source = processed_dir / input_name
        target = output_dir / output_name
        shutil.copyfile(source, target)
        entries[output_name] = {
            "path": output_name,
            "rows": count_rows(target),
            "sha256": sha256_file(target),
            "source": f"processed v3 {input_name}",
        }
    return entries


def build_derived_panels(processed_dir: Path, raw_dir: Path, output_dir: Path) -> dict[str, dict[str, Any]]:
    training_files = [processed_dir / "train.jsonl", processed_dir / "general-sd.jsonl"]
    training_texts = training_texts_from_files(training_files)

    tm1_rows = tm1_cai_rows_from_files(
        raw_dir / "taskmaster1" / "self-dialogs.json",
        raw_dir / "taskmaster1" / "test.csv",
        training_texts,
    )
    tm1_path = output_dir / "tm1-cai.jsonl"
    write_jsonl(tm1_path, tm1_rows)

    turk_text = uncorrected_turk_dialogue_path(raw_dir).read_text(encoding="utf-8")
    turk_rows = turk_dialogue_rows(turk_text, license_name=TURK_LICENSE, training_texts=training_texts)
    turk_path = output_dir / "turk.jsonl"
    write_jsonl(turk_path, turk_rows)

    zip_path = raw_dir / "vertanen-aac" / "turk.zip"
    corrected_rows = turk_corrected_rows(corrected_turk_test_text(zip_path), training_texts=training_texts)
    corrected_path = output_dir / "turk-corrected.jsonl"
    write_jsonl(corrected_path, corrected_rows)

    return {
        "tm1-cai.jsonl": {
            "path": "tm1-cai.jsonl",
            "rows": count_rows(tm1_path),
            "sha256": sha256_file(tm1_path),
            "source": "Taskmaster 1 self-dialogs.json and test.csv, first-two-utterance paper panel",
        },
        "turk.jsonl": {
            "path": "turk.jsonl",
            "rows": count_rows(turk_path),
            "sha256": sha256_file(turk_path),
            "source": "Vertanen AAC turk-dialogues.txt, uncorrected paper panel",
        },
        "turk-corrected.jsonl": {
            "path": "turk-corrected.jsonl",
            "rows": count_rows(corrected_path),
            "sha256": sha256_file(corrected_path),
            "source": "Zenodo Vertanen AAC turk.zip, corrected test.txt member",
        },
    }


def verify_canonical(entries: dict[str, dict[str, Any]]) -> None:
    mismatches = []
    for filename, expected in CANONICAL_SHA256.items():
        actual = entries[filename]["sha256"]
        if actual != expected:
            mismatches.append(f"{filename}: expected {expected}, got {actual}")
    if mismatches:
        raise RuntimeError("frozen panel hash mismatch:\n" + "\n".join(mismatches))


def main() -> None:
    args = parse_args()
    processed_dir = args.processed_dir.resolve()
    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = copy_direct_panels(processed_dir, output_dir)
    entries.update(build_derived_panels(processed_dir, raw_dir, output_dir))
    if not args.no_verify_canonical:
        verify_canonical(entries)

    manifest = {
        "schema": 1,
        "name": "initials-v3-frozen-panels",
        "data_version": "v3",
        "training_files": {
            "train.jsonl": sha256_file(processed_dir / "train.jsonl"),
            "general-sd.jsonl": sha256_file(processed_dir / "general-sd.jsonl"),
        },
        "files": entries,
    }
    write_json(output_dir / "frozen-panels.manifest.json", manifest)
    print(f"wrote {len(entries)} frozen panels to {output_dir}")


if __name__ == "__main__":
    main()
