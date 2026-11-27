"""Download GEO GSE345981 per-donor paired GEX/ADT matrices into raw/."""
import csv
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parents[3] / "test" / "candidate_download_manifest.tsv"
ACCESSION = "GSE345981"

with MANIFEST.open() as f:
    jobs = [row for row in csv.DictReader(f, delimiter="\t") if row["accession"] == ACCESSION]
if not jobs:
    raise SystemExit(f"No manifest rows for {ACCESSION}")
(HERE / "raw").mkdir(exist_ok=True)
for row in jobs:
    dst = HERE / "raw" / row["filename"]
    size = int(row["expected_bytes"]) if row["expected_bytes"] else None
    if dst.exists() and (not size or dst.stat().st_size == size):
        print("verified", dst.name, dst.stat().st_size)
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run([
        "curl", "--fail", "--location", "--retry", "8", "--retry-all-errors",
        "--retry-delay", "3", "--continue-at", "-", "--output", str(dst), row["url"]
    ]).returncode
    if rc or (size and dst.stat().st_size != size):
        raise SystemExit(f"Download failed or size mismatch: {dst.name}")
    print("downloaded", dst.name, dst.stat().st_size)
