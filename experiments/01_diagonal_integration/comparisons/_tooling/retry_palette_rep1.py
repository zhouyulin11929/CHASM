import sys,time,signal,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pool import Job
job=Job('muto2021',1,'Palette')
def stop(sig,frame):
    job.kill()
    raise SystemExit(143)
signal.signal(signal.SIGTERM,stop)
job.start('cpu-retry')
while job.poll() is None: time.sleep(5)
job.finish(job.poll())
