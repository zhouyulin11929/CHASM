"""Score available diagonal outputs, then collect late completed training runs."""
from pathlib import Path
from datetime import datetime
import os,sys,json,time,fcntl,traceback,shutil,importlib.metadata
HERE=Path(__file__).resolve().parent
ENV=Path(sys.executable).resolve().parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="8",OPENBLAS_NUM_THREADS="8",MKL_NUM_THREADS="8",NUMBA_NUM_THREADS="8",R_HOME=str(ENV/"lib/R"),R_LIBS_USER=str(ENV/"lib/R/library"))
os.environ["PATH"]=str(ENV/"bin")+os.pathsep+os.environ.get("PATH","")
import run_scores as S
import score_config as C
WORKERS=32
record=dict(pid=os.getpid(),started=datetime.now().isoformat(),workers=WORKERS,expected_runs=C.expected_runs(),scot_rep1={k:str(v) for k,v in C.SCOT_OUTPUTS.items()})
def status(stage,**kwargs):
    record.update(stage=stage,time=datetime.now().isoformat(),**kwargs)
    S.dump(HERE/"dispatch_status.json",record)
    print(json.dumps(record),flush=True)
def signature():
    return [(ds,m,r,C.run_complete(ds,m,r)) for ds in C.DATA_PATHS for m,r in C.runs(ds)]
def main():
    with (HERE/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        archive=HERE.parent/"archives"/("diagonal_scores_before_refresh_"+stamp)
        for name in ["inputs","results","logs"]:(HERE/name).mkdir(exist_ok=True)
        previous=None;round_number=0
        while True:
            current=signature()
            if current!=previous:
                round_number+=1
                status("preparing",round=round_number,ready=sum(x[3] for x in current))
                oldscope={ds:(HERE/"inputs"/ds/"obs.csv").read_bytes() for ds in C.DATA_PATHS if (HERE/"inputs"/ds/"obs.csv").exists()}
                for ds in C.DATA_PATHS:
                    S.prepare(ds)
                    scope_same=oldscope.get(ds)==(HERE/"inputs"/ds/"obs.csv").read_bytes()
                    for c in json.loads((HERE/"inputs"/ds/"coverage.json").read_text()):
                        out=HERE/"results"/ds/("rep"+str(c["rep"]))/c["method"];f=out/"metrics.json"
                        if f.exists():
                            cached=json.loads(f.read_text())
                            if not scope_same or c["status"]!="ready" or cached.get("input_sha256")!=c["input_sha256"]:
                                dest=archive/("round"+str(round_number))/ds/("rep"+str(c["rep"]))/c["method"]
                                dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(out),str(dest))
                S.summarize()
                status("scoring")
                S.run(WORKERS)
                validation=json.loads((HERE/"aggregate/validation.json").read_text())
                if validation["error_runs"] or validation["pending_runs"]:raise RuntimeError(validation)
                previous=current
            pending=C.pending_training()
            if not pending:
                status("complete",validation=json.loads((HERE/"aggregate/validation.json").read_text()))
                break
            status("waiting_for_training",pending_training=pending,validation=json.loads((HERE/"aggregate/validation.json").read_text()))
            time.sleep(30)
if __name__=="__main__":
    try:main()
    except BaseException:
        status("needs_attention",error=traceback.format_exc());raise
