#!/usr/bin/env python3
"""Resumable, parallel range download of the pediatric BM CITE-seq archive."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import md5
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen
import os


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
PARTS = RAW / ".20250917_cite_parts"
DEST = RAW / "20250917_cite.zip"
URL = "https://zenodo.org/api/records/18632238/files/20250917_cite.zip/content"
SIZE = 13_368_999_201
MD5 = "04a15667b17685e86471aae8a2754cd0"
CHUNK = 64 * 1024 * 1024
WORKERS = 8


def fetch(index: int) -> tuple[int, int]:
    start = index * CHUNK
    end = min(SIZE, start + CHUNK) - 1
    target = PARTS / f"part_{index:04d}"
    expected = end - start + 1
    if target.exists() and target.stat().st_size == expected:
        return index, expected
    for attempt in range(1, 9):
        tmp = target.with_suffix(".tmp")
        try:
            req = Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(req, timeout=180) as response, tmp.open("wb") as out:
                status = getattr(response, "status", 200)
                if status != 206:
                    raise RuntimeError(f"expected HTTP 206 for chunk {index}, got {status}")
                while True:
                    block = response.read(4 * 1024 * 1024)
                    if not block:
                        break
                    out.write(block)
            if tmp.stat().st_size != expected:
                raise RuntimeError(f"chunk {index} length {tmp.stat().st_size}, expected {expected}")
            tmp.replace(target)
            return index, expected
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 8:
                raise
            sleep(min(attempt * 3, 30))


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size == SIZE:
        print(f"Archive already present: {DEST}", flush=True)
    else:
        n = (SIZE + CHUNK - 1) // CHUNK
        done = sum(1 for i in range(n) if (PARTS / f"part_{i:04d}").exists()
                   and (PARTS / f"part_{i:04d}").stat().st_size == min(CHUNK, SIZE - i * CHUNK))
        print(f"Downloading {SIZE} bytes in {n} chunks ({done} already complete)", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(fetch, i) for i in range(n)]
            for future in as_completed(futures):
                i, nbytes = future.result()
                print(f"chunk {i + 1}/{n} complete ({nbytes} bytes)", flush=True)
        assembling = DEST.with_suffix(".zip.assembling")
        with assembling.open("wb") as out:
            for i in range(n):
                with (PARTS / f"part_{i:04d}").open("rb") as part:
                    while block := part.read(16 * 1024 * 1024):
                        out.write(block)
        assembling.replace(DEST)

    digest = md5()
    with DEST.open("rb") as stream:
        while block := stream.read(16 * 1024 * 1024):
            digest.update(block)
    actual = digest.hexdigest()
    print(f"size={DEST.stat().st_size} md5={actual}", flush=True)
    if DEST.stat().st_size != SIZE or actual != MD5:
        raise SystemExit("Downloaded archive failed size/MD5 verification")
    print("Download and MD5 verification succeeded", flush=True)
    if PARTS.exists():
        for p in PARTS.iterdir():
            p.unlink()
        PARTS.rmdir()


if __name__ == "__main__":
    main()
