#!/usr/bin/env python3
"""Download the small processed GEO archive for GSE271406."""
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271406/suppl/GSE271406_RAW.tar"
DEST = HERE / "raw" / "GSE271406_RAW.tar"
SUPPL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271406/suppl"
PATIENT_SAMPLES = (
    "PDAML1_EOC2", "PDAML2", "PDAML3", "PDAML4", "PDAML5_EOC2",
    "PDAML6", "PDAML7", "PDAML8", "PDAML9", "PDAML10",
)


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    expected = 59607040
    if not DEST.is_file() or DEST.stat().st_size != expected:
        subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-C", "-", URL, "-o", str(DEST)], check=True)
    size = DEST.stat().st_size
    if size != expected:
        raise RuntimeError(f"Unexpected archive size: {size} (expected {expected})")
    print(f"Downloaded {DEST} ({size} bytes)")
    for name in ("GSE271406_HD_feature_reference.csv.gz",
                 "GSE271406_PDAML_feature_reference.csv.gz",
                 "GSE271406_count.csv.gz"):
        target = HERE / "raw" / name
        if not target.is_file():
            subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", f"{SUPPL}/{name}", "-o", str(target)], check=True)
    for sample in PATIENT_SAMPLES:
        for suffix in ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"):
            name = f"GSE271406_{sample}_{suffix}"
            target = HERE / "raw" / name
            subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", f"{SUPPL}/{name}", "-o", str(target)], check=True)
            if target.stat().st_size == 0:
                raise RuntimeError(f"Empty GEO file: {name}")
            print(f"Downloaded {name}: {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
