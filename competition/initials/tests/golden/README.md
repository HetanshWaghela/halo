# Golden fixtures

`build_fixtures.py` writes `fixtures.jsonl` deterministically. `run_golden.py` downloads only the pinned model's tokenizer, configuration and generation configuration, then runs A3, A4 and the CPU half of B3.

```bash
python competition/initials/tests/golden/build_fixtures.py
python competition/initials/tests/golden/run_golden.py --details /tmp/initials-golden-labels.json
```
