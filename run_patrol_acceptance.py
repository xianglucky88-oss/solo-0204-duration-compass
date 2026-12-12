#!/usr/bin/env python3
"""Run the patrol acceptance harness from the project root.

Examples
--------
    python3 run_patrol_acceptance.py --quick
    python3 run_patrol_acceptance.py --workorder workorder.example.json
    python3 run_patrol_acceptance.py --quota-bytes 1200
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from durationcompass.patrol.acceptance import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
