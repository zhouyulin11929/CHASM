"""comparisons 共享数据集配置：5 次重复（rep）版。

配置约定：
- 所有方法产出位于 ``<dataset>/<method>/rep{k}/``；
- summary 位于 ``<dataset>/summary/rep{k}/``；
- 内置 §README.md 的 5 个种子（由基础种子 123 派生，见 README.md 生成代码）；
- 本轮不含 merged 口径：不提供 merge_csv()，无 merge.csv 时自然无 merged 产出。

用法（评估脚本统一）：``python make_umap.py --dataset PBMC --rep 1``
"""
from pathlib import Path
EVAL_DIR = Path(__file__).resolve().parent
REPO_DIR = EVAL_DIR
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATHS = {'PBMC': str(PROJECT_ROOT / 'data/PBMC/data_hvg.h5mu'), 'PBMC2': str(PROJECT_ROOT / 'data/PBMC2/data_hvg.h5mu'), 'HSPC': str(PROJECT_ROOT / 'data/HSPC/data_hvg.h5mu'), 'BMMC': str(PROJECT_ROOT / 'data/BMMC/data_hvg.h5mu')}
METHODS = ['CHASM', 'scMoMaT', 'MIDAS', 'scVAEIT', 'mmAAVI', 'ACE', 'StabMap', 'Palette']
METHOD_OUTFILES = {'CHASM': 'z.csv', 'scMoMaT': 'scMoMaT.csv', 'MIDAS': 'MIDAS.csv', 'scVAEIT': 'scVAEIT.csv', 'mmAAVI': 'mmAAVI.h5mu', 'ACE': 'stage2_integ.h5ad', 'StabMap': 'StabMap.csv', 'Palette': 'integ.csv'}
METHOD_RUNS = {'CHASM': {'script': 'run_CHASM.py', 'env': 'CHASM', 'gpu': 0}, 'scMoMaT': {'script': 'scMoMaT.py', 'env': 'scMoMaT', 'gpu': 1}, 'MIDAS': {'script': 'MIDAS.ipynb', 'env': 'MIDAS', 'gpu': 2}, 'scVAEIT': {'script': 'scVAEIT_.py', 'env': 'scVAEIT', 'gpu': 3}, 'mmAAVI': {'script': 'mmAAVI_.py', 'env': 'mmAAVI', 'gpu': 4}, 'ACE': {'script': 'ACE_.py', 'env': 'ACE', 'gpu': 5}, 'Palette': {'script': 'Palette.R', 'env': 'Palette', 'gpu': 6}, 'StabMap': {'script': 'StabMap.r', 'env': 'StabMap', 'gpu': None}}
SEEDS = {1: 224899942, 2: 1149664691, 3: 374463918, 4: 1749090055, 5: 1144839923}
REPS = tuple(SEEDS)

def require_dataset(dataset):
    if dataset not in DATA_PATHS:
        raise ValueError(f'未知数据集 {dataset!r}，可选：{list(DATA_PATHS)}')
    return dataset

def require_rep(rep):
    rep = int(rep)
    if rep not in SEEDS:
        raise ValueError(f'未知 rep {rep!r}，可选：{list(SEEDS)}')
    return rep

def seed_for(rep):
    return SEEDS[require_rep(rep)]

def data_path(dataset):
    require_dataset(dataset)
    return DATA_PATHS[dataset]

def dataset_dir(dataset):
    return REPO_DIR / require_dataset(dataset)

def method_out_dir(dataset, method, rep):
    """方法在某 rep 的输出目录（REP_DIR 环境变量指向的同一路径）。"""
    require_dataset(dataset)
    require_rep(rep)
    if method not in METHODS:
        raise ValueError(f'未知方法 {method!r}')
    return dataset_dir(dataset) / method / f'rep{rep}'

def results_dir(dataset, rep):
    return dataset_dir(dataset) / 'summary' / f'rep{require_rep(rep)}'

def umap_dir(dataset, rep):
    return results_dir(dataset, rep)

def method_available(dataset, method, rep):
    """该 rep 的方法整合产出是否已存在（launcher 断点续跑同口径）。"""
    p = method_out_dir(dataset, method, rep) / METHOD_OUTFILES[method]
    return p.exists()

def run_complete(dataset, method, rep):
    """exit_code==0 且产出文件存在，视为完成。"""
    d = method_out_dir(dataset, method, rep)
    ec = d / 'exit_code'
    try:
        ok = ec.read_text().strip() == '0'
    except OSError:
        ok = False
    if method in {'mmAAVI', 'scMoMaT'}:
        try:
            import json
            metadata = json.loads((d / 'run_metadata.json').read_text())
            validation = json.loads((d / 'validation.json').read_text())
            if metadata.get('constructor_seed') != seed_for(rep) or validation.get('status') != 'PASS':
                return False
        except (OSError, ValueError):
            return False
    return ok and (d / METHOD_OUTFILES[method]).exists()
