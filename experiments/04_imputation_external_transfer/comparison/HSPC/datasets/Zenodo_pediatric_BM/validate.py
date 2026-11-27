#!/usr/bin/env python3
"""Inspect the Zenodo pediatric bone marrow CITE-seq archive without unpacking it."""
from collections import Counter
from gzip import GzipFile
from pathlib import Path
from zipfile import ZipFile
import json


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "raw" / "20250917_cite.zip"
OUT = ROOT / "processed"


def read_gzip_lines(z, name):
    with z.open(name) as zipped:
        with GzipFile(fileobj=zipped) as stream:
            return [line.decode("utf-8", errors="replace").rstrip("\r\n") for line in stream]


def main():
    with ZipFile(ARCHIVE) as z:
        infos = z.infolist()
        with (OUT / "zip_manifest.tsv").open("w") as f:
            f.write("filename\tcompressed_bytes\tuncompressed_bytes\n")
            for i in infos:
                f.write(f"{i.filename}\t{i.compress_size}\t{i.file_size}\n")

        readme = z.read("20250917_cite/README_cite.txt").decode("utf-8", errors="replace")
        (OUT / "README_cite.txt").write_text(readme)
        matrix_entries = [
            n for n in z.namelist()
            if "/filtered_feature_bc_matrix/features.tsv.gz" in n
        ]
        samples = []
        panel_sets = []
        gene_sets = []
        for features_path in matrix_entries:
            features = read_gzip_lines(z, features_path)
            prefix = features_path.removesuffix("features.tsv.gz")
            barcodes = read_gzip_lines(z, prefix + "barcodes.tsv.gz")
            with z.open(prefix + "matrix.mtx.gz") as zipped:
                with GzipFile(fileobj=zipped) as matrix:
                    dimension_line = next(
                        line.decode().strip() for line in matrix if not line.startswith(b"%")
                    )
            matrix_shape = list(map(int, dimension_line.split()))
            feature_types = Counter()
            adt_features, genes = [], []
            for line in features:
                parts = line.split("\t")
                kind = parts[2] if len(parts) > 2 else "unknown"
                feature_types[kind] += 1
                name = parts[1] if len(parts) > 1 else parts[0]
                (adt_features if kind == "Antibody Capture" else genes).append(name)
            path_parts = Path(features_path).parts
            sample = path_parts[path_parts.index("raw_data") + 1]
            samples.append({
                "library": sample,
                "feature_file": features_path,
                "cells": len(barcodes),
                "matrix_shape": matrix_shape,
                "feature_types": dict(feature_types),
                "matrix_dimensions_match": matrix_shape[:2] == [len(features), len(barcodes)],
                "duplicate_barcodes": len(barcodes) - len(set(barcodes)),
            })
            panel_sets.append(set(adt_features))
            gene_sets.append(set(genes))

        common_adt = sorted(set.intersection(*panel_sets)) if panel_sets else []
        common_genes = sorted(set.intersection(*gene_sets)) if gene_sets else []
        summary = {
            "record": "Zenodo 10.5281/zenodo.18632238",
            "archive": ARCHIVE.name,
            "archive_bytes": ARCHIVE.stat().st_size,
            "archive_members": len(infos),
            "archive_uncompressed_bytes": sum(i.file_size for i in infos),
            "library_count": len(samples),
            "filtered_total_cells": sum(s["cells"] for s in samples),
            "all_matrices_dimensions_match": all(s["matrix_dimensions_match"] for s in samples),
            "adt_features_common_to_all_libraries": common_adt,
            "gene_features_common_to_all_libraries_count": len(common_genes),
            "samples": samples,
        }
    (OUT / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "adt_features.tsv").write_text("feature\n" + "\n".join(common_adt) + "\n")
    for sample in samples:
        print(json.dumps(sample))
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
