"""Build the evaluation inputs consumed by the sealed fresh-set prospective grids."""

# ruff: noqa: T201
import argparse
from pathlib import Path

from competition.initials.evaluation.prospective import DEFAULT_FRESH_SEED, build_prospective_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--seed", type=int, default=DEFAULT_FRESH_SEED)
    args = parser.parse_args()
    manifest = build_prospective_inputs(args.root.resolve(), args.seed)
    print(f"fresh_rows={manifest['main']['rows']}")
    print(f"authorship_rows={manifest['authorship']['rows']}")
    print(f"memory_scenarios={manifest['memory_privacy']['scenarios']}")
    print(f"wrote {args.root.resolve() / 'submission' / 'fresh' / 'eval' / 'manifest.json'}")


if __name__ == "__main__":
    main()
