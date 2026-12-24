"""Keep a hidden local job awake until it finishes or reaches the wall limit."""
import ctypes,os,time,subprocess,sys
from pathlib import Path
P=Path('runs/air_cf20m')
P.mkdir(exist_ok=True)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONIOENCODING='utf-8')
kernel=ctypes.windll.kernel32 if os.name=='nt' else None
def keep_awake(flags):
    if kernel:return kernel.SetThreadExecutionState(flags)
def deadline():
    f=P/'deadline.txt'
    return float(os.environ.get('AC_CUT',f.read_text().strip() if f.exists() else 'inf'))
def run(job):
    seed,tag=job.split('-')
    os.environ['AC_SEED']=seed
    folder=P/('s'+seed)/tag
    for attempt in range(3):
        if time.time()>=deadline() or any((q/k).exists() for q in (folder,folder.parent) for k in ('FINISH','PAUSE')):return False
        proc=subprocess.Popen([sys.executable,'-u','acf20_train.py',tag])
        print(time.ctime(),'launched',job,'pid',proc.pid,flush=True)
        while proc.poll() is None:
            try:proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                f=folder/'resume.pt'
                if f.exists() and time.time()-f.stat().st_mtime>900:print(time.ctime(),'STALE',job,flush=True)
        if proc.returncode==0:return True
        print(time.ctime(),'error',job,proc.returncode,flush=True)
        time.sleep(25)
    raise RuntimeError(job)
if __name__=='__main__':
    print(time.ctime(),'awake',keep_awake(0x80000001),flush=True)
    try:
        for job in sys.argv[1:]:
            if not run(job):break
    finally:keep_awake(0x80000000)
