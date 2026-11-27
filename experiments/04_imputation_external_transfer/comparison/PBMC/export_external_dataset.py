from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXP = ROOT / "experiments/04_imputation_external_transfer"
PBMC = EXP / "comparison/PBMC"
METHODS = ("CHASM", "scVAEIT", "reference_mean")

def main():
    for accession in ("GSE345981", "GSE314416"):
        proc = PBMC / "datasets" / accession / "processed"
        sample_dirs = sorted(proc.glob("Healthy_*")) if accession == "GSE345981" else sorted((proc / "donors").glob("*/"))
        matrices = {m: [] for m in METHODS}
        truths = []
        for sample in sample_dirs:
            if accession == "GSE345981":
                truth = pd.read_csv(sample / "CHASM/true_relative.csv", index_col=0)
                cells, columns = truth.index.astype(str), truth.columns.astype(str)
                values = truth.to_numpy(float)
                preds = {m: pd.read_csv(sample / m / "pred_relative.csv", index_col=0) for m in METHODS}
                for m, frame in preds.items():
                    if not frame.index.equals(truth.index) or not frame.columns.equals(truth.columns):
                        raise ValueError(f"{accession}/{sample.name}: {m} matrix does not align with truth")
                    matrices[m].append(pd.DataFrame(frame.to_numpy(float), index=[f"{sample.name}:{c}" for c in cells], columns=columns))
            else:
                truth_file = sample / "query_adt.npz"
                if not truth_file.exists() or not all((sample / m / "pred_relative.npz").exists() for m in METHODS):
                    continue
                with np.load(truth_file, allow_pickle=True) as f:
                    cells = f["cells"].astype(str)
                    channels = f["features"].astype(str)
                    raw = f["counts"].astype(float)
                truth_values = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1.0)
                columns = [f"protein:{x}" for x in channels]
                truths.append(pd.DataFrame(truth_values, index=[f"{sample.name}:{c}" for c in cells], columns=columns))
                for m in METHODS:
                    with np.load(sample / m / "pred_relative.npz", allow_pickle=True) as f:
                        pred_cells = f["cells"].astype(str)
                        pred_channels = [f"protein:{x}" for x in f["channels"].astype(str)]
                        pred = f["prediction"].astype(float)
                    if not np.array_equal(cells, pred_cells) or pred_channels != columns or pred.shape != truth_values.shape:
                        raise ValueError(f"{accession}/{sample.name}: {m} matrix does not align with truth")
                    matrices[m].append(pd.DataFrame(pred, index=[f"{sample.name}:{c}" for c in cells], columns=columns))
                continue
            truths.append(pd.DataFrame(values, index=[f"{sample.name}:{c}" for c in cells], columns=columns))
        if not truths:
            raise RuntimeError(f"No scored samples found for {accession}")
        truth = pd.concat(truths)
        if not truth.index.is_unique:
            raise ValueError(f"Duplicate cell IDs in {accession}")
        for method in METHODS[:-1]:
            pred = pd.concat(matrices[method])
            if not pred.index.equals(truth.index) or not pred.columns.equals(truth.columns):
                raise ValueError(f"{accession}/{method}: aggregated predictions do not align with truth")
            out = PBMC / method / accession
            out.mkdir(parents=True, exist_ok=True)
            truth.to_csv(out / "true_relative.csv")
            pred.to_csv(out / "pred_relative.csv")
        print(f"{accession}: exported {len(truth):,} cells x {truth.shape[1]} proteins")

if __name__ == "__main__":
    main()
