#!/usr/bin/env python3
"""Predict GSE309593 using the shared, dual-masking BMMC reference."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    runner = Path(__file__).resolve().parents[2] / "CHASM/predict_external.py"
    runpy.run_path(str(runner))["main"](["--dataset", "GSE309593"])
