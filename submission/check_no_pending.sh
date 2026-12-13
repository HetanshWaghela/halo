#!/bin/sh
set -u

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
status=0

check_file() {
    if [ -f "$1" ] && grep -q 'PENDING-RESULT:' "$1"; then
        printf 'PENDING marker remains: %s\n' "$1"
        status=1
    fi
}

for name in ARTIFACT-CARD.md CHECKLIST.md DATASET-CARD.md MODEL-CARD.md OVERLAP.md REPRODUCE.md WRITEUP.md; do
    check_file "$root/$name"
done

staging="$root/../../staging"
if [ -d "$staging" ]; then
    for file in \
        "$staging/initials-writeup/README.md" \
        "$staging/initials-writeup/WRITEUP.md" \
        "$staging/initials-writeup/index.html" \
        "$staging/initials-adapter/README.md" \
        "$staging/initials-evidence/README.md" \
        "$staging/initials-evidence/REDACTIONS.md"; do
        check_file "$file"
    done
fi

if [ "$status" -ne 0 ]; then
    exit 1
fi
printf 'no pending markers in publishable files\n'
