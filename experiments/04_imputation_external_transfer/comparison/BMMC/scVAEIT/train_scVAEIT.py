#!/usr/bin/env python3
"""Train and save the BMMC scVAEIT reference model."""
import argparse
import sys
from pathlib import Path

import mudata as md

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir() and (p / "data").is_dir())
MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR))
from scVAEIT_utils import train_and_save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    reference = md.read_h5mu(ROOT / "data" / "BMMC" / "data_hvg.h5mu")
    loss = train_and_save(reference, args.epochs, Path(__file__).resolve().parent, args.seed)
    print(f"BMMC scVAEIT training complete; final loss={loss:.6f}", flush=True)


if __name__ == "__main__":
    main()
