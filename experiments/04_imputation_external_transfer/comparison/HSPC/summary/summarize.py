#!/usr/bin/env python3
"""Update the HSPC external comparison from saved predictions."""
from pathlib import Path
import sys
TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK.parent))
from summarize_external import summarize
if __name__ == '__main__':
    summarize(TASK)
