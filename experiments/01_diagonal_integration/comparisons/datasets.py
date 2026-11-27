from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
REPO_DIR = HERE
MATRIX = {'muto2021': ['CHASM', 'GLUE', 'mmAAVI', 'scMoMaT', 'Palette', 'SCOT'], 'MOP5b_diagonal': ['CHASM', 'GLUE', 'mmAAVI', 'scMoMaT', 'Palette', 'SCOT'], 'triple': ['CHASM', 'GLUE', 'mmAAVI', 'scMoMaT']}
METHODS = ['CHASM', 'GLUE', 'mmAAVI', 'scMoMaT', 'Palette', 'SCOT']
METHOD_RUNS = {'CHASM': {'script': 'run_CHASM.py', 'env': 'CHASM'}, 'GLUE': {'script': 'GLUE.py', 'env': 'GLUE'}, 'mmAAVI': {'script': 'mmAAVI_.py', 'env': 'mmAAVI'}, 'scMoMaT': {'script': 'scMoMaT.py', 'env': 'scMoMaT'}, 'SCOT': {'script': 'SCOT.py', 'env': 'SCOT'}, 'Palette': {'script': 'Palette.R', 'env': 'Palette'}}
METHOD_OUTFILES = {'CHASM': 'CHASM.csv', 'GLUE': 'glue.h5mu', 'mmAAVI': 'mmAAVI.h5mu', 'scMoMaT': 'scMoMaT.npy', 'SCOT': 'SCOT.npy', 'Palette': 'integ.csv'}
DATA_PATHS = {'muto2021': str(__import__('pathlib').Path(__import__('os').environ['MOSAIC_ROOT']) / 'data/muto2021/data_hvg.h5mu'), 'MOP5b_diagonal': str(__import__('pathlib').Path(__import__('os').environ['MOSAIC_ROOT']) / 'experiments/01_diagonal_integration/comparisons/MOP5b_diagonal/data_hvg.h5mu'), 'triple': str(__import__('pathlib').Path(__import__('os').environ['MOSAIC_ROOT']) / 'data/triple/data_hvg.h5mu')}
SCOT_MODS = {d: ['rna', 'atac'] for d in DATA_PATHS}
SEEDS = dict(enumerate([224899942, 1149664691, 374463918, 1749090055, 1144839923], 1))
REPS = tuple(SEEDS)

def require_dataset(d):
    if d not in MATRIX:
        raise ValueError(d)
    return d

def methods(d, rep=None):
    available = MATRIX[require_dataset(d)]
    if rep is None:
        return available
    rep = require_rep(rep)
    return [m for m in available if m != "SCOT" or rep == 1]

def runs(d, reps=None):
    return [(m, r) for r in (REPS if reps is None else reps) for m in methods(d, r)]


def require_rep(r):
    r = int(r)
    if r not in SEEDS:
        raise ValueError(r)
    return r

def seed_for(r):
    return SEEDS[require_rep(r)]

def data_path(d):
    return DATA_PATHS[require_dataset(d)]

def dataset_dir(d):
    return HERE / require_dataset(d)

def method_out_dir(d, m, r):
    if m not in methods(d, r):
        raise ValueError((d, m))
    return dataset_dir(d) / m / f'rep{require_rep(r)}'

def results_dir(d, r):
    return dataset_dir(d) / 'summary' / f'rep{require_rep(r)}'
umap_dir = results_dir

def run_complete(d, m, r):
    p = method_out_dir(d, m, r)
    try:
        return (p / 'exit_code').read_text().strip() == '0' and (p / METHOD_OUTFILES[m]).stat().st_size > 0 and (p / 'validation.json').exists()
    except OSError:
        return False
method_available = run_complete
