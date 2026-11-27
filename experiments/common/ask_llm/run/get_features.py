from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
import sys

import mudata as mu

data = sys.argv[1]

project_root = Path(__file__).resolve().parents[4]
mdata = mu.read(project_root / 'data' / data / 'data_hvg.h5mu')

features = {}

for mod in mdata.mod.keys():
    features[mod] = mdata.mod[mod].var_names

Path("../features").mkdir(parents=True, exist_ok=True)

for key, items in features.items():
    with open(f'../features/{key}.txt', 'w', encoding='utf-8') as f:
        for item in items:
            f.write(f'{item}\n')
