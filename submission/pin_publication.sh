#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: bash submission/pin_publication.sh \
  --dataset-repo OWNER/NAME --dataset-revision HEX40 \
  --adapter-repo OWNER/NAME --adapter-revision HEX40 \
  --evidence-repo OWNER/NAME --evidence-revision HEX40 \
  [--writeup-url URL] [--post-url URL] [--trajectory-url URL | --no-trajectories]
  [--ack-handle HANDLE] [--ack-date YYYY-MM-DD] [--agents-inline YAML]
  [--final-review]

Fill the immutable publication values in submission/reproduce.sh,
submission/eval_public.sh, competition/submission.yaml and the acknowledgment
line in competition/SUBMISSION.md after the public Hugging Face repositories
exist. The script edits files in place and never uploads or pushes anything.
--root is accepted for tests. --final-review refuses to run while any
publication or participant substitution token remains.
USAGE
}

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATASET_REPO=""
DATASET_REVISION=""
ADAPTER_REPO=""
ADAPTER_REVISION=""
EVIDENCE_REPO=""
EVIDENCE_REVISION=""
WRITEUP_URL=""
POST_URL=""
TRAJECTORY_URL=""
NO_TRAJECTORIES=0
ACK_HANDLE=""
ACK_DATE=""
AGENTS_INLINE=""
FINAL_REVIEW=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --root) ROOT=$2; shift 2 ;;
    --dataset-repo) DATASET_REPO=$2; shift 2 ;;
    --dataset-revision) DATASET_REVISION=$2; shift 2 ;;
    --adapter-repo) ADAPTER_REPO=$2; shift 2 ;;
    --adapter-revision) ADAPTER_REVISION=$2; shift 2 ;;
    --evidence-repo) EVIDENCE_REPO=$2; shift 2 ;;
    --evidence-revision) EVIDENCE_REVISION=$2; shift 2 ;;
    --writeup-url) WRITEUP_URL=$2; shift 2 ;;
    --post-url) POST_URL=$2; shift 2 ;;
    --trajectory-url) TRAJECTORY_URL=$2; shift 2 ;;
    --no-trajectories) NO_TRAJECTORIES=1; shift ;;
    --ack-handle) ACK_HANDLE=$2; shift 2 ;;
    --ack-date) ACK_DATE=$2; shift 2 ;;
    --agents-inline) AGENTS_INLINE=$2; shift 2 ;;
    --final-review) FINAL_REVIEW=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

export PIN_ROOT=$ROOT
export PIN_DATASET_REPO=$DATASET_REPO
export PIN_DATASET_REVISION=$DATASET_REVISION
export PIN_ADAPTER_REPO=$ADAPTER_REPO
export PIN_ADAPTER_REVISION=$ADAPTER_REVISION
export PIN_EVIDENCE_REPO=$EVIDENCE_REPO
export PIN_EVIDENCE_REVISION=$EVIDENCE_REVISION
export PIN_WRITEUP_URL=$WRITEUP_URL
export PIN_POST_URL=$POST_URL
export PIN_TRAJECTORY_URL=$TRAJECTORY_URL
export PIN_NO_TRAJECTORIES=$NO_TRAJECTORIES
export PIN_ACK_HANDLE=$ACK_HANDLE
export PIN_ACK_DATE=$ACK_DATE
export PIN_AGENTS_INLINE=$AGENTS_INLINE
export PIN_FINAL_REVIEW=$FINAL_REVIEW

python3 - <<'PY'
import os
import re
import sys
from pathlib import Path

root = Path(os.environ["PIN_ROOT"]).resolve()
values = {
    "dataset_repo": os.environ["PIN_DATASET_REPO"],
    "dataset_revision": os.environ["PIN_DATASET_REVISION"],
    "adapter_repo": os.environ["PIN_ADAPTER_REPO"],
    "adapter_revision": os.environ["PIN_ADAPTER_REVISION"],
    "evidence_repo": os.environ["PIN_EVIDENCE_REPO"],
    "evidence_revision": os.environ["PIN_EVIDENCE_REVISION"],
}
required = list(values)
missing = [name for name in required if not values[name]]
if missing:
    raise SystemExit("missing required arguments: " + ", ".join("--" + name.replace("_", "-") for name in missing))

repo_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
hex_re = re.compile(r"^[0-9a-f]{40}$")
for name, value in values.items():
    if name.endswith("_repo") and not repo_re.fullmatch(value):
        raise SystemExit(f"{name} must have the form OWNER/NAME: {value}")
    if name.endswith("_revision") and not hex_re.fullmatch(value):
        raise SystemExit(f"{name} must be 40 lowercase hex characters: {value}")

optional_urls = {
    "writeup_url": os.environ["PIN_WRITEUP_URL"],
    "post_url": os.environ["PIN_POST_URL"],
    "trajectory_url": os.environ["PIN_TRAJECTORY_URL"],
}
for name, value in optional_urls.items():
    if value and not value.startswith("https://"):
        raise SystemExit(f"{name} must be an https URL: {value}")

adapter_url = f"https://huggingface.co/{values['adapter_repo']}/tree/{values['adapter_revision']}"
dataset_url = f"https://huggingface.co/datasets/{values['dataset_repo']}/tree/{values['dataset_revision']}"
evidence_url = f"https://huggingface.co/datasets/{values['evidence_repo']}/tree/{values['evidence_revision']}"

paths = {
    "reproduce": root / "submission" / "reproduce.sh",
    "eval_public": root / "submission" / "eval_public.sh",
    "manifest": root / "competition" / "submission.yaml",
    "description": root / "competition" / "SUBMISSION.md",
}
for label, path in paths.items():
    if not path.is_file():
        raise SystemExit(f"missing {label}: {path}")

texts = {label: path.read_text(encoding="utf-8") for label, path in paths.items()}
replacements = {
    "reproduce": {
        "DATA_REPO=${INITIALS_DATA_REPO:-hetanshwaghela/initials-data}": f"DATA_REPO=${{INITIALS_DATA_REPO:-{values['dataset_repo']}}}",
        "__PUBLIC_DATASET_REVISION__": values["dataset_revision"],
    },
    "eval_public": {
        "__PUBLIC_ADAPTER_REPO__": values["adapter_repo"],
        "__PUBLIC_ADAPTER_REVISION__": values["adapter_revision"],
    },
    "manifest": {
        "__PUBLICATION_ADAPTER_REPO_URL__": adapter_url,
        "__PUBLICATION_DATASET_REPO_URL__": dataset_url,
        "__PUBLICATION_EVIDENCE_REPO_URL__": evidence_url,
    },
}
if optional_urls["writeup_url"]:
    replacements["manifest"]["__PUBLICATION_WRITEUP_URL__"] = optional_urls["writeup_url"]
if optional_urls["post_url"]:
    replacements["manifest"]["__PUBLICATION_X_POST_URL__"] = optional_urls["post_url"]
if optional_urls["trajectory_url"]:
    replacements["manifest"]["__PUBLICATION_TRAJECTORY_URL__"] = optional_urls["trajectory_url"]

guard = '''if [ "$DATA_REVISION" = "__PUBLIC_DATASET_REVISION__" ]; then
  echo "INITIALS_DATA_REVISION is still the publication placeholder; set it to the immutable public dataset commit" >&2
  exit 2
fi
'''
if guard not in texts["reproduce"]:
    raise SystemExit("submission/reproduce.sh does not contain the pre-publication guard")
texts["reproduce"] = texts["reproduce"].replace(guard, "", 1)

for label, pairs in replacements.items():
    text = texts[label]
    for old, new in pairs.items():
        if old not in text:
            raise SystemExit(f"{paths[label]} does not contain required substitution text: {old}")
        text = text.replace(old, new)
    texts[label] = text

if os.environ["PIN_NO_TRAJECTORIES"] == "1":
    if os.environ["PIN_TRAJECTORY_URL"]:
        raise SystemExit("--no-trajectories cannot be combined with --trajectory-url")
    marker = 'trajectories: ["__PUBLICATION_TRAJECTORY_URL__"]'
    if marker not in texts["manifest"]:
        raise SystemExit("competition/submission.yaml does not contain the trajectory substitution entry")
    texts["manifest"] = texts["manifest"].replace(marker, "trajectories: []", 1)

ack_handle = os.environ["PIN_ACK_HANDLE"]
ack_date = os.environ["PIN_ACK_DATE"]
if ack_handle or ack_date:
    if not ack_handle or not ack_date:
        raise SystemExit("--ack-handle and --ack-date must be supplied together")
    if not re.fullmatch(r"20[0-9]{2}-[01][0-9]-[0-3][0-9]", ack_date):
        raise SystemExit("--ack-date must use YYYY-MM-DD")
    for token, value in (("__ENTRANT_ACK_HANDLE__", ack_handle), ("__ENTRANT_ACK_DATE__", ack_date)):
        if token not in texts["description"]:
            raise SystemExit(f"competition/SUBMISSION.md does not contain {token}")
        texts["description"] = texts["description"].replace(token, value)

agents_inline = os.environ["PIN_AGENTS_INLINE"]
if agents_inline:
    if "\n" in agents_inline or not agents_inline.strip().startswith("{"):
        raise SystemExit("--agents-inline must be one line of inline YAML entries beginning with '{'")
    marker = 'agents: [{name: "__PARTICIPANT_AGENT_NAME__", model: "__PARTICIPANT_AGENT_MODEL__"}]'
    if marker not in texts["manifest"]:
        raise SystemExit("competition/submission.yaml does not contain the participant agent substitution entry")
    texts["manifest"] = texts["manifest"].replace(marker, "agents: [" + agents_inline + "]", 1)

if os.environ["PIN_FINAL_REVIEW"] == "1":
    unresolved = []
    for label in ("manifest", "description"):
        for token in re.findall(r"__(?:PUBLIC|PUBLICATION|ENTRANT|PARTICIPANT)_[A-Z0-9_]+__", texts[label]):
            unresolved.append(f"{label}:{token}")
    if unresolved:
        raise SystemExit("final_review requires every substitution token to be filled: " + ", ".join(sorted(set(unresolved))))
    marker = "final_review: false"
    if marker not in texts["manifest"]:
        raise SystemExit("final_review is not false; refusing to guess its state")
    texts["manifest"] = texts["manifest"].replace(marker, "final_review: true", 1)

for label, path in paths.items():
    path.write_text(texts[label], encoding="utf-8")
    print(f"updated {path}")
PY
