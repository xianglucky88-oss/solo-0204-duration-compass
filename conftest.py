"""Pytest compatibility: ensure the project root is importable.

The project is standard-library only and also runs under
``python3 -m unittest discover -s tests`` (which puts the working directory on
``sys.path``).  This conftest makes bare ``pytest`` invocations work as well.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
