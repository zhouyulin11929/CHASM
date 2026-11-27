#!/usr/bin/env python3
"""Download the complete public Zenodo record for E-MTAB-16321."""
import concurrent.futures
import json
import pathlib
import subprocess
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw"
RECORD = "15127495"


def download_one(item):
    key = item["key"]
    if key.startswith("Healthy_") or key in {"healthy_samples_seurat_object.rds", "healthy_filtered_cells.csv"}:
        target = RAW / "E-MTAB-16321_Healthy" / key
    elif key.startswith("P") and key.endswith("_feature_bc_matrix.h5"):
        target = RAW / "E-MTAB-16321_AML" / key
    else:
        target = RAW / "metadata" / "supplementary" / key
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == item["size"]:
        return f"SKIP {target.name} ({item['size']} bytes)"
    url = item["links"]["self"]
    temporary = target.with_name(target.name + ".part")
    result = subprocess.run(
        ["curl", "-fL", "--retry", "5", "--retry-delay", "2",
         "--connect-timeout", "30", "-o", str(temporary), url],
        capture_output=True, text=True,
    )
    if result.returncode:
        return f"ERROR {target.name}: {result.stderr[-500:]}"
    actual = temporary.stat().st_size
    if actual != item["size"]:
        return f"ERROR {target.name}: got {actual}, expected {item['size']} bytes"
    temporary.replace(target)
    return f"OK {target.name} ({actual} bytes)"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        f"https://zenodo.org/api/records/{RECORD}",
        headers={"User-Agent": "Mosaic-external-transfer/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        record = json.load(response)
    items = record["files"]
    total = sum(item["size"] for item in items)
    print(f"{record['metadata']['title']}: {len(items)} files, {total} bytes", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(download_one, items))
    for result in results:
        print(result, flush=True)
    if any(result.startswith("ERROR") for result in results):
        raise SystemExit("Some files failed; rerun to resume missing files.")


if __name__ == "__main__":
    main()
