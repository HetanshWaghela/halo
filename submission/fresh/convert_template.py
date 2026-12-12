#!/usr/bin/env python3
"""Command wrapper for the fresh-exchange template converter."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition.initials.evaluation.fresh_template import main

if __name__ == "__main__":
    main()
