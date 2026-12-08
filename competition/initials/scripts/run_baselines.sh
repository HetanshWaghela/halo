#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
DATA_CACHE=$(realpath -m "${1:-${INITIALS_BASELINE_DATA_CACHE:-/tmp/initials-baseline-data}}")
OUTPUT=$(realpath -m "${2:-${INITIALS_BASELINE_OUTPUT:-/tmp/initials-baselines}}")
WORK="$OUTPUT/work"
REFERENCE="$WORK/reference"
LOGS="$OUTPUT/logs"
WORKERS=${INITIALS_BASELINE_WORKERS:-4}
TM1_TRAIN_URL="https://raw.githubusercontent.com/google-research-datasets/Taskmaster/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-1-2019/train-dev-test/train.csv"
TM1_TRAIN_SHA256="88e48f53524ed123dfc57733ccc23f80e176d1e057d7ea46a62a01ddce02626e"

if command -v python >/dev/null 2>&1; then
    PYTHON=${PYTHON:-python}
else
    PYTHON=${PYTHON:-python3}
fi

processed_valid() {
    local dir="$1"
    [ -f "$dir/manifest.json" ] || return 1
    "$PYTHON" - "$dir" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
try:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for split in ("train", "dev", "taskmaster1-test"):
        info = manifest["splits"][split]
        digest = hashlib.sha256((root / info["path"]).read_bytes()).hexdigest()
        if digest != info["sha256"]:
            raise ValueError(split)
except (OSError, KeyError, ValueError, json.JSONDecodeError):
    raise SystemExit(1)
PY
}

evaluate_trigram() {
    local model="$1"
    local items="$2"
    local output_dir="$3"
    local label="$4"
    mkdir -p "$output_dir"
    "$PYTHON" -m competition.initials.evaluation.baselines.trigram evaluate \
        --model "$model" \
        --items "$items" \
        --output-dir "$output_dir" \
        --label "$label" \
        --workers "$WORKERS" \
        --beam-width 32 \
        --max-per-symbol 200 \
        2>&1 | tee "$LOGS/${label}-$(basename "$output_dir").log"
}

cd "$ROOT"
mkdir -p "$WORK" "$REFERENCE" "$LOGS"

PROCESSED="$DATA_CACHE/processed"
if ! processed_valid "$PROCESSED"; then
    "$PYTHON" -m competition.initials.data.build \
        --cache "$DATA_CACHE" \
        --output "$PROCESSED" \
        2>&1 | tee "$LOGS/data-build.log"
    processed_valid "$PROCESSED"
fi

TRAIN="$PROCESSED/train.jsonl"
DEV="$PROCESSED/dev.jsonl"
TM1="$PROCESSED/taskmaster1-test.jsonl"
TRAIN_SHA256=$(sha256sum "$TRAIN" | awk '{print $1}')
printf 'processed=%s\ntrain_sha256=%s\n' "$PROCESSED" "$TRAIN_SHA256" | tee "$LOGS/inputs.log"

"$PYTHON" - "$TRAIN" "$WORK/training-pool-sentences.txt" <<'PY' 2>&1 | tee "$LOGS/extract-training-pool.log"
import hashlib
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
output = Path(sys.argv[2])
rows = 0
written = 0
skipped = 0
digest = hashlib.sha256()
with source.open(encoding="utf-8") as inp, output.open("w", encoding="utf-8", newline="\n") as out:
    for line in inp:
        rows += 1
        row = json.loads(line)
        meta = row.get("meta", {})
        if meta.get("panel") == "general" or not str(meta.get("letters", "")):
            skipped += 1
            continue
        messages = row.get("messages", [])
        if not messages or messages[-1].get("role") != "assistant":
            skipped += 1
            continue
        sentence = str(messages[-1].get("content", "")).strip()
        if not sentence:
            skipped += 1
            continue
        encoded = (sentence + "\n").encode("utf-8")
        digest.update(encoded)
        out.write(sentence + "\n")
        written += 1
print(f"rows={rows} written={written} skipped_general_or_empty={skipped} sha256={digest.hexdigest()}")
PY

TRAIN_CSV="$REFERENCE/taskmaster1-train.csv"
if [ ! -f "$TRAIN_CSV" ] || ! printf '%s  %s\n' "$TM1_TRAIN_SHA256" "$TRAIN_CSV" | sha256sum -c - >/dev/null 2>&1; then
    curl -fsSL "$TM1_TRAIN_URL" -o "$TRAIN_CSV.tmp"
    mv "$TRAIN_CSV.tmp" "$TRAIN_CSV"
fi
printf '%s  %s\n' "$TM1_TRAIN_SHA256" "$TRAIN_CSV" | sha256sum -c - | tee "$LOGS/taskmaster1-train-csv.log"

"$PYTHON" - "$ROOT" "$DATA_CACHE/raw" "$PROCESSED/manifest.json" "$TRAIN_CSV" "$REFERENCE" <<'PY' 2>&1 | tee "$LOGS/extract-reference-corpora.log"
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from competition.initials.data.dialogues import iter_taskmaster_file

raw = Path(sys.argv[2])
manifest_path = Path(sys.argv[3])
train_csv = Path(sys.argv[4])
output = Path(sys.argv[5])
train_ids = {line.split(",", 1)[0].strip() for line in train_csv.open(encoding="utf-8") if line.strip()}
sentences = []
dialogues = 0
for dialogue in iter_taskmaster_file(raw / "taskmaster1" / "self-dialogs.json", "taskmaster1", "CC-BY-4.0"):
    if dialogue.dialogue_id in train_ids:
        dialogues += 1
        sentences.extend(text for speaker, text in dialogue.turns if speaker == "writer")
(output / "taskmaster1-train-writer.txt").write_text("\n".join(sentences) + "\n", encoding="utf-8")
print(f"taskmaster1_train_dialogues={dialogues} sentences={len(sentences)}")

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
dev_scenarios = set(manifest["counts"]["taskmaster2_dev_scenarios"])
sentences = []
dialogues = 0
for domain in ("flights", "food-ordering", "hotels", "music", "restaurant-search", "sports"):
    for dialogue in iter_taskmaster_file(raw / "taskmaster2" / f"{domain}.json", "taskmaster2", "CC-BY-4.0", domain):
        if dialogue.scenario in dev_scenarios or dialogue.scenario.startswith("movies:"):
            continue
        dialogues += 1
        sentences.extend(text for speaker, text in dialogue.turns if speaker == "writer")
(output / "taskmaster2-train-writer.txt").write_text("\n".join(sentences) + "\n", encoding="utf-8")
print(f"taskmaster2_train_dialogues={dialogues} sentences={len(sentences)}")
PY

"$PYTHON" -m competition.initials.evaluation.baselines.trigram train \
    --input "$WORK/training-pool-sentences.txt" \
    --output "$WORK/trigram-training-pool.json.gz" \
    2>&1 | tee "$LOGS/trigram-training-pool-train.log"
"$PYTHON" -m competition.initials.evaluation.baselines.trigram train \
    --input "$REFERENCE/taskmaster2-train-writer.txt" \
    --output "$WORK/trigram-taskmaster2-train.json.gz" \
    2>&1 | tee "$LOGS/trigram-taskmaster2-train-train.log"
"$PYTHON" -m competition.initials.evaluation.baselines.trigram train \
    --input "$REFERENCE/taskmaster1-train-writer.txt" \
    --output "$WORK/trigram-taskmaster1-train.json.gz" \
    2>&1 | tee "$LOGS/trigram-taskmaster1-train-train.log"
"$PYTHON" -m competition.initials.evaluation.baselines.word_keyboard train \
    --input "$WORK/training-pool-sentences.txt" \
    --output "$WORK/word-keyboard-training-pool.json.gz" \
    2>&1 | tee "$LOGS/word-keyboard-training-pool-train.log"

evaluate_trigram "$WORK/trigram-training-pool.json.gz" "$DEV" "$OUTPUT/trigram/dev" "trigram-training-pool"
evaluate_trigram "$WORK/trigram-training-pool.json.gz" "$TM1" "$OUTPUT/trigram/taskmaster1-test" "trigram-training-pool"
evaluate_trigram "$WORK/trigram-taskmaster2-train.json.gz" "$DEV" "$OUTPUT/trigram-matched/dev" "trigram-taskmaster2-train"
evaluate_trigram "$WORK/trigram-taskmaster1-train.json.gz" "$TM1" "$OUTPUT/trigram-matched/taskmaster1-test" "trigram-taskmaster1-train"

for panel in dev taskmaster1-test; do
    if [ "$panel" = dev ]; then
        ITEMS="$DEV"
    else
        ITEMS="$TM1"
    fi
    mkdir -p "$OUTPUT/word-keyboard/$panel" "$OUTPUT/phrase-list/$panel" "$OUTPUT/literal/$panel"
    "$PYTHON" -m competition.initials.evaluation.baselines.word_keyboard evaluate \
        --model "$WORK/word-keyboard-training-pool.json.gz" \
        --items "$ITEMS" \
        --output-dir "$OUTPUT/word-keyboard/$panel" \
        --label word-keyboard-training-pool \
        --workers "$WORKERS" \
        2>&1 | tee "$LOGS/word-keyboard-$panel.log"
    "$PYTHON" -m competition.initials.evaluation.baselines.phrase_list \
        --items "$ITEMS" \
        --output-dir "$OUTPUT/phrase-list/$panel" \
        --label saved-phrase-list \
        2>&1 | tee "$LOGS/phrase-list-$panel.log"
    "$PYTHON" -m competition.initials.evaluation.baselines.literal \
        --items "$ITEMS" \
        --output-dir "$OUTPUT/literal/$panel" \
        --label literal-typing \
        2>&1 | tee "$LOGS/literal-$panel.log"
    cp "$OUTPUT/literal/$panel/scored-items.jsonl" "$OUTPUT/literal/$panel/per-item.jsonl"
done

"$PYTHON" - "$OUTPUT" <<'PY' 2>&1 | tee "$LOGS/write-summary.log"
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
metrics = ("exact_words@1", "exact_words@3", "exact_words@5")
tool_panels = {
    "trigram": ("dev", "taskmaster1-test"),
    "trigram-matched": ("dev", "taskmaster1-test"),
    "word-keyboard": ("dev", "taskmaster1-test"),
    "phrase-list": ("dev", "taskmaster1-test"),
    "literal": ("dev", "taskmaster1-test"),
}


def bundle(scores, wording):
    rows = scores["all"] if wording is None else scores.get("by_wording", {}).get(wording, {})
    return {
        "items": rows.get("items", 0),
        **{metric: rows.get(metric, {"hits": 0, "rate": 0.0}) for metric in metrics},
    }


def cell(summary, wording, metric):
    if summary.get("oracle_output") or summary.get("exact_not_applicable"):
        return "n/a"
    scores = summary["scores"]
    rows = scores["all"] if wording is None else scores.get("by_wording", {}).get(wording, {})
    value = rows.get(metric, {"hits": 0, "rate": 0.0})
    return f"{value['hits']}/{rows.get('items', 0)} ({100.0 * value['rate']:.2f}%)"


document = {"schema": 1, "tools": {}}
lines = [
    "| tool | panel | exact@1 all | exact@3 all | exact@5 all | exact@1 new | exact@3 new | exact@5 new |",
    "|---|---|---|---|---|---|---|---|",
]
for tool, panels in tool_panels.items():
    document["tools"][tool] = {"panels": {}}
    for panel in panels:
        path = root / tool / panel / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        entry = {
            "summary": str(path),
            "system": summary.get("system"),
            "all": bundle(summary["scores"], None) if "scores" in summary else None,
            "new": bundle(summary["scores"], "new") if "scores" in summary else None,
        }
        if "effort" in summary:
            entry["effort"] = summary["effort"]
        if summary.get("oracle_output"):
            entry["oracle_output"] = True
        if summary.get("exact_not_applicable"):
            entry["exact_not_applicable"] = True
        document["tools"][tool]["panels"][panel] = entry
        cells = [cell(summary, None, metric) for metric in metrics]
        cells += [cell(summary, "new", metric) for metric in metrics]
        lines.append(f"| {tool} | {panel} | " + " | ".join(cells) + " |")

text = "\n".join(lines) + "\n"
(root / "summary-table.md").write_text(text, encoding="utf-8")
payload = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
(root / "summary.json").write_text(payload, encoding="utf-8")
print(text, end="")
print(f"summary_sha256={hashlib.sha256(payload.encode('utf-8')).hexdigest()}")
PY

printf 'wrote %s\n' "$OUTPUT"
