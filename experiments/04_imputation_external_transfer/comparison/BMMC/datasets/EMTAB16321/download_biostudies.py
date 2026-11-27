#!/usr/bin/env python3
"""Download all processed 10x matrices and MAGE-TAB files from BioStudies."""
import concurrent.futures
import json
import pathlib
import subprocess
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw"
ACCESSION = "E-MTAB-16321"


def file_items(node, found):
    if isinstance(node, dict):
        entries = node.get("files")
        if isinstance(entries, list):
            stack = list(entries)
            while stack:
                item = stack.pop()
                if isinstance(item, list):
                    stack.extend(item)
                elif isinstance(item, dict) and item.get("type") == "file" and item.get("path"):
                    found[item["path"]] = item
        for value in node.values():
            file_items(value, found)
    elif isinstance(node, list):
        for value in node:
            file_items(value, found)


def download_one(item, base):
    name = item["path"]
    if name.startswith("Healthy_"):
        target = RAW / "E-MTAB-16321_Healthy" / name
    else:
        target = RAW / "metadata" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = item.get("size")
    if target.exists() and expected is not None and target.stat().st_size == expected:
        return f"SKIP {name} ({expected} bytes)"
    url = base + "/Files/" + urllib.parse.quote(name)
    temporary = target.with_name(target.name + ".part")
    result = subprocess.run(
        ["curl", "-fL", "--retry", "5", "--retry-delay", "2",
         "--connect-timeout", "30", "-o", str(temporary), url],
        capture_output=True, text=True,
    )
    if result.returncode:
        return f"ERROR {name}: {result.stderr[-500:]}"
    actual = temporary.stat().st_size
    if expected is not None and actual != expected:
        return f"ERROR size {name}: got {actual}, expected {expected} bytes"
    temporary.replace(target)
    return f"OK {name} ({actual} bytes)"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{ACCESSION}",
        headers={"User-Agent": "Mosaic-external-transfer/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        study = json.load(response)
    info_request = urllib.request.Request(
        f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{ACCESSION}/info",
        headers={"User-Agent": "Mosaic-external-transfer/1.0"},
    )
    with urllib.request.urlopen(info_request, timeout=60) as response:
        info = json.load(response)
    found = {}
    file_items(study, found)
    items = [item for item in found.values()
             if item["path"].startswith("Healthy_")
             or item["path"] in ("E-MTAB-16321.idf.txt", "E-MTAB-16321.sdrf.txt")]
    total = sum(item.get("size", 0) for item in items)
    print(f"{ACCESSION}: {len(items)} files, {total} bytes", flush=True)
    base = info["httpLink"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda item: download_one(item, base), items))
    for result in results:
        print(result, flush=True)
    if any(result.startswith("ERROR") for result in results):
        raise SystemExit("Some BioStudies files failed; rerun to resume missing files.")


if __name__ == "__main__":
    main()
