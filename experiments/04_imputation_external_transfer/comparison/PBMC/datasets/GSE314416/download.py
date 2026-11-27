#!/usr/bin/env python3
"""Download the processed GEO archive and annotations for GSE314416."""
import csv
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parents[3] / "test" / "candidate_download_manifest.tsv"
ACCESSION = "GSE314416"

with MANIFEST.open() as handle:
    jobs = [row for row in csv.DictReader(handle, delimiter="\t") if row["accession"] == ACCESSION]
if len(jobs) != 4:
    raise SystemExit(f"Expected 4 manifest rows for {ACCESSION}; found {len(jobs)}")
(HERE / "raw").mkdir(exist_ok=True)
for row in jobs:
    dest = HERE / "raw" / row["filename"]
    expected = int(row["expected_bytes"]) if row["expected_bytes"] else None
    if dest.exists() and dest.stat().st_size > 0 and (expected is None or dest.stat().st_size == expected):
        print("verified", dest.name, dest.stat().st_size, flush=True)
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([
        "curl", "--fail", "--location", "--retry", "8", "--retry-all-errors",
        "--retry-delay", "3", "--continue-at", "-", "--output", str(dest), row["url"],
    ])
    if result.returncode or not dest.exists() or dest.stat().st_size == 0:
        raise SystemExit(f"Download failed: {dest.name}")
    if expected is not None and dest.stat().st_size != expected:
        raise SystemExit(f"Size mismatch: {dest.name}: {dest.stat().st_size} != {expected}")
    print("downloaded", dest.name, dest.stat().st_size, flush=True)
