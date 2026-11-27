"""comparisons GPU 资源池调度器（取代波次串行 run_matrix.sh）。

模型：全局任务队列 + 14 个 GPU 槽（物理卡 0-6，每卡 2 并发；96GB 显存富余，
卡 7 占用不用）+ 3 个 CPU 槽（ACE / StabMap / Palette；本机 768 核充裕）。
任一槽空出即投队列中第一个同类兼容任务；
方法与卡号解耦（脚本统一 cuda:0，槽位经 CUDA_VISIBLE_DEVICES 注入）。

- 断点续跑：datasets.run_complete()（exit_code==0 且产出存在）自动跳过；
- 台账：RUN_MANIFEST.csv 逐条 started,dataset,method,rep,seed,rc,has_output；
- UMAP：某 (dataset, rep) 的 8 方法全部尝试完（含最终失败项）后自动排一个 CPU
  任务跑 make_umap.py（缺失方法自动跳过；umap.csv 比全部 exit_code 新则跳过）；
- 顺序：rep 优先（先让每个 rep 在 4 数据集上成对齐全）；全部方法（含 MIDAS）
  同队列 FIFO，槽位空出即投下一个兼容任务；
- 每任务独立进程组（start_new_session），SIGTERM 调度器会带走全部子进程
  （含 nbconvert 的 ipykernel、DataLoader worker）。

用法（服务器，comparisons/ 内）：
    nohup /opt/miniforge3/bin/python3 run_pool.py > pool.log 2>&1 &
    /opt/miniforge3/bin/python3 run_pool.py --datasets PBMC --reps 1   # 调试子集
"""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
HERE = Path(__file__).resolve().parent
CONDA_SH = os.environ.get('MOSAIC_CONDA_SH', '/opt/miniforge3/etc/profile.d/conda.sh')
DS_ORDER = ['PBMC', 'PBMC2', 'BMMC', 'HSPC']
GPU_SLOTS = [str(c) for c in range(7) for _ in range(2)]
CPU_SLOTS = ['cpu-a', 'cpu-b', 'cpu-c']
CPU_METHODS = {'ACE', 'StabMap', 'Palette'}
METHODS_ORDER = ['CHASM', 'scMoMaT', 'scVAEIT', 'mmAAVI', 'StabMap', 'Palette', 'ACE', 'MIDAS']
POLL_S = 5

def now():
    return datetime.now().isoformat(timespec='seconds')

def log(msg):
    print(f'[{now()}] {msg}', flush=True)

class Job:
    """一次方法运行或一次 UMAP 生成。"""

    def __init__(self, ds, rep, method):
        self.ds, self.rep, self.method = (ds, rep, method)
        self.seed = D.seed_for(rep)
        self.kind = 'cpu' if method == 'UMAP' or method in CPU_METHODS else 'gpu'
        self.proc = None
        self.logf = None
        self.started = None
        self.slot = None
        self.ecfile = None

    @property
    def label(self):
        return f'{self.ds}/{('summary' if self.method == 'UMAP' else self.method)}/rep{self.rep}'

    def rep_dir(self):
        return D.method_out_dir(self.ds, self.method, self.rep)

    def start(self, slot):
        if self.method == 'UMAP':
            env_name, conda_env = (D.results_dir(self.ds, self.rep), 'CHASM')
            env_name.mkdir(parents=True, exist_ok=True)
            inner = f'exec python "{HERE}/make_umap.py" --dataset "{self.ds}" --rep {self.rep}'
            self.logf_path = env_name / 'make_umap.log'
            self.ecfile = env_name / 'make_umap_exit_code'
        else:
            rdir = self.rep_dir()
            rdir.mkdir(parents=True, exist_ok=True)
            run = D.METHOD_RUNS[self.method]['script']
            if run.endswith('.ipynb'):
                inner = f'exec jupyter nbconvert --to notebook --execute --inplace "{self.method}/{run}"'
            elif run.endswith(('.R', '.r')):
                inner = f'exec Rscript "{self.method}/{run}"'
            else:
                inner = f'exec python "{self.method}/{run}"'
            conda_env = D.METHOD_RUNS[self.method]['env']
            self.logf_path = rdir / 'training.log'
            self.ecfile = rdir / 'exit_code'
        env = dict(os.environ, PYTHONHASHSEED=str(self.seed), OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', NUMBA_NUM_THREADS='8', NUMEXPR_NUM_THREADS='8', PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
        env['PYTHONPATH'] = str(D.PROJECT_ROOT / 'CHASM') + os.pathsep + env.get('PYTHONPATH', '')
        if self.method in {'mmAAVI', 'scMoMaT'}:
            inner = inner.replace('exec ', '')
            inner += f' && "{Path.home()}/.conda/envs/CHASM/bin/python" "{HERE}/validate_run.py" --dataset "{self.ds}" --method "{self.method}" --rep {self.rep}'
        if self.method != 'UMAP':
            source = HERE / self.ds / self.method / D.METHOD_RUNS[self.method]['script']
            meta = dict(dataset=self.ds, method=self.method, rep=self.rep, seed=self.seed, constructor_seed=self.seed if self.method in {'mmAAVI', 'scMoMaT'} else None, source=str(source), script_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            (self.rep_dir() / 'run_metadata.json').write_text(json.dumps(meta, indent=2))
        if self.method == 'UMAP' or self.kind == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        else:
            env['CUDA_VISIBLE_DEVICES'] = slot
        if self.method not in ('UMAP',):
            env.update(REP_SEED=str(self.seed), REP_DIR=str(self.rep_dir()))
        if self.method == 'ACE':
            env.update(OMP_NUM_THREADS='32', MKL_NUM_THREADS='32', OPENBLAS_NUM_THREADS='32')
        if self.method == 'scVAEIT':
            env['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
            env['TF_NUM_INTRAOP_THREADS'] = '16'
            env['TF_NUM_INTEROP_THREADS'] = '4'
            env['OMP_NUM_THREADS'] = '16'
        cmd = ['bash', '-c', f'source {CONDA_SH} && conda activate {conda_env} && {inner}']
        self.logf = open(self.logf_path, 'wb')
        self.started = now()
        self.slot = slot
        self.proc = subprocess.Popen(cmd, cwd=HERE / self.ds, env=env, stdout=self.logf, stderr=subprocess.STDOUT, start_new_session=True)
        log(f'launch [{slot}] {self.label} (env={conda_env}, seed={self.seed})')

    def poll(self):
        return self.proc.poll() if self.proc else None

    def finish(self, rc):
        if self.logf:
            self.logf.close()
        self.ecfile.write_text(str(rc))
        if self.method != 'UMAP':
            has = 'yes' if (self.rep_dir() / D.METHOD_OUTFILES[self.method]).exists() else 'no'
            manifest = HERE / 'RUN_MANIFEST.csv'
            first = not manifest.exists()
            with manifest.open('a') as f:
                if first:
                    f.write('started,dataset,method,rep,seed,rc,has_output\n')
                f.write(f'{self.started},{self.ds},{self.method},{self.rep},{self.seed},{rc},{has}\n')
        log(f'done   {self.label} rc={rc} ({self.started} → {now()})')

    def kill(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except OSError:
                pass

def umap_pending(ds, rep):
    """8 方法全部已尝试（各自有 exit_code 文件，允许失败），且 umap.csv 不比
    全部 exit_code 新 → 需要（重）跑 UMAP。缺失/失败方法由 make_umap 自动跳过。"""
    ecs = []
    for m in D.METHODS:
        ec = D.method_out_dir(ds, m, rep) / 'exit_code'
        if not ec.exists():
            return False
        ecs.append(ec.stat().st_mtime)
    umap_csv = D.results_dir(ds, rep) / 'umap.csv'
    if umap_csv.exists() and umap_csv.stat().st_mtime > max(ecs):
        return False
    return True

def build_queue(datasets, reps, methods=None):
    methods = METHODS_ORDER if methods is None else methods
    q = []
    for rep in reps:
        for ds in datasets:
            for m in methods:
                if not D.run_complete(ds, m, rep):
                    q.append(Job(ds, rep, m))
    return q

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='*', default=DS_ORDER)
    ap.add_argument('--reps', nargs='*', type=int, default=list(D.REPS))
    ap.add_argument('--methods', nargs='+', choices=D.METHODS, default=None)
    ap.add_argument('--skip-umap', action='store_true')
    args = ap.parse_args()
    datasets = [D.require_dataset(d) for d in args.datasets]
    reps = [D.require_rep(r) for r in args.reps]
    lock = (HERE / 'pool.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pidfile = HERE / 'pool.pid'
    if pidfile.exists():
        try:
            old = int(pidfile.read_text().strip())
            os.kill(old, 0)
            sys.exit(f'已有调度器在运行 (pid={old})；先停止它')
        except (ValueError, OSError):
            pass
    pidfile.write_text(str(os.getpid()))
    stopping = []

    def on_term(signum, _frame):
        stopping.append(signum)
        log('收到停止信号：终止全部子进程后退出')
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    queue = build_queue(datasets, reps, args.methods)
    n_done = sum((1 for r in reps for d in datasets for m in D.METHODS if D.run_complete(d, m, r)))
    log(f'池启动：待跑 {len(queue)}（GPU {sum((1 for j in queue if j.kind == 'gpu'))}/CPU {sum((1 for j in queue if j.kind == 'cpu'))}），已就绪跳过 {n_done}/{len(reps) * len(datasets) * len(D.METHODS)}，槽位 GPU×{len(GPU_SLOTS)}+CPU×{len(CPU_SLOTS)}')
    running = []
    gpu_free, cpu_free = (list(GPU_SLOTS), list(CPU_SLOTS))
    umap_queued = set()
    n_run = n_fail = 0

    def dispatch():
        for pool, kind in ((gpu_free, 'gpu'), (cpu_free, 'cpu')):
            while pool and queue and (not stopping):
                idx = next((i for i, j in enumerate(queue) if j.kind == kind), None)
                if idx is None:
                    break
                job = queue.pop(idx)
                job.start(pool.pop(0))
                running.append((job, pool))

    def maybe_queue_umap():
        if args.skip_umap:
            return
        for rep in reps:
            for ds in datasets:
                key = (ds, rep)
                if key in umap_queued or not umap_pending(ds, rep):
                    continue
                busy = any(((j.ds, j.rep) == key and j.method != 'UMAP' for j, _ in running)) or any(((j.ds, j.rep) == key for j in queue))
                if not busy:
                    umap_queued.add(key)
                    queue.append(Job(ds, rep, 'UMAP'))
                    log(f'queue  UMAP {ds} rep{rep}（8 方法已全部尝试，缺项自动跳过）')
    exit_code = 0
    try:
        while True:
            if stopping:
                for j, _ in running:
                    j.kill()
                time.sleep(3)
                exit_code = 143
                break
            for k in range(len(running) - 1, -1, -1):
                j, pool = running[k]
                if j.poll() is None:
                    continue
                rc = j.poll()
                running.pop(k)
                pool.append(j.slot)
                j.finish(rc)
                n_run += 1
                if rc != 0:
                    n_fail += 1
            maybe_queue_umap()
            dispatch()
            if not running and (not queue):
                break
            time.sleep(POLL_S)
    finally:
        try:
            pidfile.unlink()
        except OSError:
            pass
    n_ok = sum((1 for r in reps for d in datasets for m in D.METHODS if D.run_complete(d, m, r)))
    log(f'池结束：本次完成任务 {n_run}（失败 {n_fail}）；方法就绪 {n_ok}/{len(reps) * len(datasets) * len(D.METHODS)}')
    sys.exit(exit_code if exit_code else 0 if n_fail == 0 else 1)
if __name__ == '__main__':
    main()
