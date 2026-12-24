"""5v5 behavioral cloning data. Teacher uses the simulator's L3 fight branch only."""
import argparse,random,time,os,json
from pathlib import Path
import numpy as np
from combat import ROOT
from long_runtime import FastEnv

OUT=ROOT/"runs/bc5"
DATA=OUT/"demo"
BLOCK=12500
BLOCKS=120

def save_json(path,d):
    p=path.with_suffix(".json.tmp")
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    p.replace(path)


def teacher(env,rng):
    # Give the teacher a private random stream; leave scripted opponent untouched.
    old=env.opponent_rng
    env.opponent_rng=rng
    a=np.zeros((5,4),np.int64)
    try:
        for i in range(1,6):
            if not env.sim.unit_exists(i):continue
            u=env.sim.get_unit(i)
            opp,h,v,f,m,_=env._hardcoded_opp(u,i)
            assert opp==env.opp_to_attack[i]
            # Use a canonical index for each physically equivalent turn direction.
            # The 13-logit MAPPO head and simulator are unchanged.
            d=(h-u.heading+180)%360-180
            turn=6+(1 if d>1e-6 else -1 if d< -1e-6 else 0)
            speed=max(0,min(8,round((v-100)*8/(u.max_speed-100))))
            a[i-1]=[turn,speed,int(f),int(m and u.ac_type==1)]
    finally:
        env.opponent_rng=old
    return a


def block(env,b):
    path=DATA/f"{b:03}.npz"
    if path.is_file():return
    tick=time.monotonic()
    n=BLOCK if b>=0 else 5000
    x=np.empty((n*5,29),np.float32)
    y=np.empty((n*5,4),np.uint8)
    counts=np.empty(n,np.uint8)
    done=True
    k=ep=0
    result=[]
    first=2_000_000+10000*b if b>=0 else 4_000_000
    for j in range(n):
        if done:
            key=first+ep
            obs,_=env.reset(key)
            rng=random.Random(key+70_000_000)
            ep+=1
        a=teacher(env,rng)
        alive=obs[:,-1]>.5
        length=int(alive.sum())
        x[k:k+length]=obs[alive]
        y[k:k+length]=a[alive]
        counts[j]=length
        k+=length
        obs,_,_,done=env.step(a)
        if done:
            result.append((key,j+1,env.steps,env.result))
    assert ep<10000 and k==counts.sum() and (y[:k,0]>=5).all() and (y[:k,0]<=7).all()
    assert np.isfinite(x[:k]).all() and not y[:k,3][x[:k,-2]==0].any()
    tmp=path.with_suffix(".tmp")
    with tmp.open('wb') as f:
        np.savez(f,obs=x[:k],actions=y[:k],live=counts)
    save_json(path.with_suffix(".json"),dict(block=b,episodes=result,samples=k,steps=n,first=first))
    tmp.replace(path)
    print(b,n,k,len(result),sum(r[-1]=='win' for r in result),round(n/(time.monotonic()-tick),1),"step/s",flush=True)


def run(worker,workers):
    DATA.mkdir(parents=True,exist_ok=True)
    env=FastEnv(5)
    if worker==0:block(env,-1)
    for b in range(worker,BLOCKS,workers):
        if (OUT/"PAUSE").exists():break
        block(env,b)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=int,required=True)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    run(args.worker,args.workers)
