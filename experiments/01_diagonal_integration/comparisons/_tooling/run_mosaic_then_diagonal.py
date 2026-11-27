"""After corrected-seed mosaic training, run diagonal and mosaic scIB concurrently."""
from pathlib import Path
from datetime import datetime
import fcntl
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[2]
M=ROOT/'experiments/00_mosaic_integration/comparisons'
PY='/opt/miniforge3/bin/python3'
SCORE_PY=str(Path(os.environ.get("MOSAIC_ENVS_DIR", str(Path.home()/".conda/envs"))) / "Mosaic_scib_full/bin/python")
children={}
logs=[]
adopted=None

def dump(status,**kw):
    value=dict(status=status,time=datetime.now().isoformat(),**kw)
    path=HERE/'sequence_status.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
    print(json.dumps(value),flush=True)

def alive(rec):
    try:
        p=Path('/proc')/str(rec['pid'])
        stat=(p/'stat').read_text().rsplit(')',1)[1].split()
        return stat[0]!='Z' and stat[19]==rec['start_ticks'] and (p/'cwd').resolve()==Path(rec['cwd'])
    except OSError:
        return False

def stop(sig,frame):
    if adopted and alive(adopted):
        os.kill(adopted['pid'],signal.SIGTERM)
    for name,proc in children.items():
        if proc.poll() is None:
            if name=='mosaic_scores':os.killpg(proc.pid,signal.SIGTERM)
            else:proc.terminate()
    for proc in children.values():
        try:proc.wait(timeout=45)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
    dump('stopped',signal=sig)
    raise SystemExit(128+sig)

def config(folder,name):
    spec=importlib.util.spec_from_file_location(name,folder/'datasets.py')
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value

def launch(name,folder,cmd,logpath,env=None):
    log=open(logpath,'a');logs.append(log)
    proc=subprocess.Popen(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,
                          env=env,start_new_session=True)
    children[name]=proc
    print('LAUNCHED',name,proc.pid,flush=True)
    return proc

def main():
    global adopted
    with (HERE/'sequence.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (HERE/'sequence.pid').write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        adoption=HERE/'_tooling/adopt_mosaic_pool.json'
        adopted=json.loads(adoption.read_text()) if adoption.exists() else None
        if adopted and alive(adopted):
            dump('running',stage='mosaic_seed_rerun',training_scheduler_pid=adopted['pid'],
                 next=['diagonal','mosaic_scores'],skip_BMMC_scVAEIT=True)
            while alive(adopted):time.sleep(5)
        md=config(M,'mosaic_config')
        missing=[dict(dataset=d,method=m,rep=r) for d in md.DATA_PATHS
                 for m in ['mmAAVI','scMoMaT'] for r in md.REPS if not md.run_complete(d,m,r)]
        if missing:
            dump('needs_attention',stage='mosaic_seed_rerun',missing=missing)
            return 1
        # No scVAEIT rerun and no UMAP prerequisite. scIB reads original latent.
        diagonal=launch('diagonal',HERE,[PY,'-u','run_pool.py'],HERE/'diagonal.log')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',
                 OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',NUMBA_NUM_THREADS='8')
        scores=launch('mosaic_scores',M/'scores',[SCORE_PY,'-u','run_scores.py','run','--workers','12'],
                      M/'scores/dispatch.log',env=env)
        previous=None
        while True:
            rc={name:proc.poll() for name,proc in children.items()}
            if rc!=previous:
                dump('running',stage='diagonal_and_mosaic_scores',
                     pids={name:proc.pid for name,proc in children.items()},returncodes=rc,
                     skip_BMMC_scVAEIT=True,score_workers=12)
                previous=rc.copy()
            if all(v is not None for v in rc.values()):break
            time.sleep(10)
        dd=config(HERE,'diagonal_config')
        missing=[dict(dataset=d,method=m,rep=r) for d in dd.MATRIX for r in dd.REPS
                 for m in dd.methods(d, r) if not dd.run_complete(d,m,r)]
        validation=M/'scores/validation.json'
        score_validation=json.loads(validation.read_text()) if validation.exists() else {}
        good_scores=scores.returncode==0 and score_validation.get('status') in ['PASS','PASS_WITH_MISSING_TRAINING_RUNS']
        good_diagonal=diagonal.returncode==0 and not missing
        dump('complete' if good_scores and good_diagonal else 'needs_attention',
             stage='diagonal_and_mosaic_scores',returncodes=rc,diagonal_missing=missing,
             mosaic_score_validation=score_validation,skip_BMMC_scVAEIT=True)
        return 0 if good_scores and good_diagonal else 1

if __name__=='__main__':
    try:sys.exit(main())
    finally:
        for log in logs:log.close()
        try:(HERE/'sequence.pid').unlink()
        except OSError:pass
