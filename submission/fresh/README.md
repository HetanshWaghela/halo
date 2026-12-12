1. Copy `TEMPLATE.txt` to `ENTRIES.txt` and write 150 to 200 blocks, including 30 to 40 two-row `PAIR` blocks whose targets differ but share initials.
2. Run `python3 submission/fresh/convert_template.py --template submission/fresh/ENTRIES.txt --output-dir submission/fresh/build`, review the counts, then commit `ENTRIES.txt` and `build/`.
3. Before any fresh model output exists, run `bash submission/fresh/seal.sh` (it refuses wrong final counts); evaluate `build/dialogs.jsonl` as the main input and `build/context-diagnostic.jsonl` separately with `competition/initials/evaluation/fresh.py`.
