#!/usr/bin/env python3
"""Update the shared BMMC external comparison from saved predictions."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
sys.path.insert(0, str(TASK.parent))
from summarize_external import summarize
if __name__ == "__main__":
    summarize(TASK)
