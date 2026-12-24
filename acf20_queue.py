"""Three local training slots. A new pair is added by increasing the seed count file."""
import os,time,sys,subprocess,json
from pathlib import Path
from acf20_guard import keep_awake,P,deadline
CUT=deadline()
Path('logs').mkdir(exist_ok=True)
for file in ('seeds.txt','slots.txt'):
    if not (P/file).exists():(P/file).write_text('1')
TAGS=('short','learn','base')
def jobs():
    seeds=int((P/'seeds.txt').read_text().strip())
    assert 1<=seeds<=4
    for s in range(42,42+seeds):
        for tag in TAGS:
            yield s,tag
def completed(folder):
    path=folder/'complete.json'
    return path.exists() and json.loads(path.read_text())['step']==20000000
def launch(job):
    seed,tag=job
    label=f'{seed}-{tag}'
    print(time.ctime(),'start',label,flush=True)
    with open(f'logs/ac20_new_{label}.log','a') as out,open(f'logs/ac20_new_{label}.err','a') as err:
        return subprocess.Popen([sys.executable,'-u','acf20_guard.py',label],stdout=out,stderr=err)
def main():
    live={}
    failed=set()
    while True:
        for job,child in list(live.items()):
            if child.poll() is not None:
                print(time.ctime(),'exit',job,child.returncode,flush=True)
                del live[job]
                if child.returncode:failed.add(job)
        ending=time.time()>=CUT or (P/'STOP_QUEUE').exists()
        if not ending:
            for job in jobs():
                seed,tag=job
                path=P/f's{seed}'/tag
                if job in live or job in failed or any((p/k).exists() for p in (path,path.parent) for k in ('FINISH','PAUSE')):continue
                if completed(path):continue
                if len(live)>=int((P/'slots.txt').read_text().strip()):break
                live[job]=launch(job)
        if not live:
            if not failed and all(completed(P/f's{s}'/t) for s,t in jobs()):
                (P/'TRAINING_DONE').touch()
            return
        time.sleep(15)
if __name__=='__main__':
    print(time.ctime(),'awake',keep_awake(0x80000001),flush=True)
    try:main()
    finally:keep_awake(0x80000000)
