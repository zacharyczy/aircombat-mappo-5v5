"""Paired extension of the frozen 2M protocol. Run via acf20_guard.py."""
import os, sys, shutil, time
from pathlib import Path
SEED=int(os.getenv("AC_SEED","42"))
import air_cf as c
from air_cf_run import output
ROOT=c.ROOT/"runs/air_cf20m"
END=20_000_000
def deadline():
    f=ROOT/'deadline.txt'
    return float(os.environ.get('AC_CUT',f.read_text().strip() if f.exists() else 'inf'))
CUT=deadline()
PHASES=(500000,2000000,10000000,END)
if os.getenv('AC_FAST','1')=='1':
    from acf20_fast import enable
    enable()
    if os.getenv('AC_FAST_BRANCH','1')=='1':
        import acf20_branch
        acf20_branch.enable()
c.SEED=SEED
c.OUT=ROOT/f"s{SEED}"
c.END=END
c.write_rows=output
_original=c.initial_lane
def lane(i):
    ctx=_original(i)
    if SEED!=42:
        ctx['seed']+=(SEED-42)*300000
        ctx['rng']=c.torch.Generator().manual_seed(3042+4*(SEED-42)+i).get_state()
    return ctx
c.initial_lane=lane

def point(t):
    if t in PHASES or not t:return t
    start=max([0]+[k for k in PHASES if k<t])
    return start+((t-start+8191)//8192)*8192
TICKS=set(point(k) for k in range(0,END+1,250000))
c.marker=lambda t:t in TICKS

def train(tag,limit=END):
    if limit<=0 or limit>END or limit%16:raise ValueError('Use a positive multiple of 16 up to 20M')
    assert tag in ('base','short','learn')
    dest=c.OUT/tag
    if SEED==42 and not dest.exists() and (c.ROOT/'runs/air_cf2m'/tag/'resume.pt').exists():
        tmp=c.OUT/(tag+'_init')
        shutil.copytree(c.ROOT/'runs/air_cf2m'/tag,tmp,ignore=shutil.ignore_patterns('complete.json','final.pt','test','validation'),dirs_exist_ok=True)
        tmp.rename(dest)
    latest=dest/"resume.pt"
    step=c.torch.load(latest,weights_only=True,map_location="cpu")["steps"] if latest.exists() else 0
    if step>limit:raise ValueError('Existing checkpoint exceeds requested target')
    for target in [s for s in PHASES if s<limit]+[limit]:
        if target<=step:continue
        if time.time()>=CUT or any((p/x).exists() for p in (dest,c.OUT) for x in ('PAUSE','FINISH')):break
        c.run(tag,target,CUT)
        step=c.torch.load(latest,weights_only=True,map_location="cpu")["steps"]
        if step<target:break
    print('stopped',tag,SEED,step,flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag',choices=['base','short','learn'])
    p.add_argument('--limit',type=int,default=END)
    args=p.parse_args()
    train(args.tag,args.limit)
