"""Score five repeated fits and one SCOT rep1 fit per supported dataset."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import datasets as D

DATA_PATHS = D.DATA_PATHS
REPS = D.REPS
METHOD_OUTFILES = D.METHOD_OUTFILES
SCOT_OUTPUTS = {ds: D.method_out_dir(ds, "SCOT", 1) / "SCOT.npy"
                for ds in DATA_PATHS if "SCOT" in D.methods(ds)}

runs = D.runs
seed_for = D.seed_for
method_out_dir = D.method_out_dir
run_complete = D.run_complete

def expected_runs():
    return sum(len(runs(ds)) for ds in DATA_PATHS)

def pending_training():
    return [dict(dataset=ds, method=m, rep=r)
            for ds in DATA_PATHS for m, r in runs(ds)
            if not run_complete(ds, m, r)
            and not (method_out_dir(ds, m, r) / "exit_code").exists()]
