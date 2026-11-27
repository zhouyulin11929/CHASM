"""Resume diagonal comparisons, including one SCOT rep1 run."""
from pathlib import Path
import sys,os,json,time,subprocess,signal,fcntl
from datetime import datetime
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import datasets as D

def main():
    lock=(HERE/"sequence.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (HERE/"sequence.pid").write_text(str(os.getpid()))
    with (HERE/"diagonal.log").open("a") as log:
        proc=subprocess.Popen(["/opt/miniforge3/bin/python3","-u","run_pool.py"],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        stop=[]
        for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda sig,frame:stop.append(sig))
        while True:
            if stop and proc.poll() is None:proc.terminate();proc.wait(timeout=50)
            missing=[dict(dataset=ds,method=m,rep=r) for ds in D.MATRIX for r in D.REPS for m in D.methods(ds, r) if not D.run_complete(ds,m,r)]
            rc=proc.poll();total=sum(len(D.runs(ds)) for ds in D.MATRIX)
            record=dict(status="stopped" if stop else "running" if rc is None else "complete" if rc==0 and not missing else "needs_attention",time=datetime.now().isoformat(),stage="diagonal_scot_rep1",pids=dict(diagonal=proc.pid,supervisor=os.getpid()),returncode=rc,total=total,completed=total-len(missing),missing=missing,excluded_methods=[],palette_seed_corrected=True,mosaic_scores="stale after CHASM/Palette reruns; not launched here")
            tmp=HERE/"sequence_status.tmp";tmp.write_text(json.dumps(record,indent=2)+"\n");tmp.replace(HERE/"sequence_status.json")
            if rc is not None:break
            time.sleep(10)
    (HERE/"sequence.pid").unlink(missing_ok=True)
    return 0 if record["status"]=="complete" else 1
if __name__=="__main__":sys.exit(main())
