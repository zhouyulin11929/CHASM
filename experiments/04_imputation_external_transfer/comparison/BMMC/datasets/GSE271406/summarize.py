#!/usr/bin/env python3
"""Regenerate the GSE271406 BMMC external-transfer summary."""
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK.parent))
from summarize_external import summarize


if __name__ == "__main__":
    summarize(TASK)
