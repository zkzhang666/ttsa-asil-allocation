#!/usr/bin/env python3
"""Command-line entry point for the current manuscript method."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.two_stage_scheme_method import main


if __name__ == "__main__":
    raise SystemExit(main())
