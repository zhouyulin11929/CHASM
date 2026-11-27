"""Path-independent metrics shared by PBMC masking and external-transfer evaluations."""
import hashlib
import numpy as np
import pandas as pd


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def correlations(true, pred, axis):
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if axis == 1:
        true, pred = true.T, pred.T
    true = true - true.mean(axis=0, keepdims=True)
    pred = pred - pred.mean(axis=0, keepdims=True)
    denom = np.sqrt((true * true).sum(axis=0) * (pred * pred).sum(axis=0))
    return np.divide((true * pred).sum(axis=0), denom,
                     out=np.full(denom.shape, np.nan), where=denom > 0)


def evaluate(true, pred, method, output):
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    cell = correlations(true, pred, axis=1)
    feature = correlations(true, pred, axis=0)
    out_dir = output["dir"]
    pd.DataFrame({"cell": output["cells"], "pearson": cell}).to_csv(
        out_dir / f"{method}_cell_pearson.csv", index=False)
    pd.DataFrame({"feature": output["features"], "pearson": feature}).to_csv(
        out_dir / f"{method}_feature_pearson.csv", index=False)
    error = pred - true
    return {"method": method, "n_cells": int(true.shape[0]),
            "n_features": int(true.shape[1]),
            "mean_cell_pearson": float(np.nanmean(cell)),
            "mean_feature_pearson": float(np.nanmean(feature)),
            "relative_rmse": float(np.sqrt(np.mean(error ** 2))),
            "relative_mae": float(np.mean(np.abs(error)))}
