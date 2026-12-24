"""Independent frozen simulation. Keep 1,000 new test scenarios out of selection."""
import os,random,time,json,argparse
from pathlib import Path
import numpy as np
import torch
from il_demo import teacher
from il_finetune import OUT,BC,POINTS,Terminal,Sampler,fingerprint,restore,sha,atomic,save_json,write_rows,wait_bc
from evaluate import records,greedy
from audit import check_outcome

SPLITS={"validation":(7000000,200),"test":(13000000,1000)}
MODES=("greedy","sample")


def summary(rows):
    n=len(rows)
    counts={e:sum(r["result"]==e for r in rows) for e in ("win","loss","draw","timeout")}
    assert sum(counts.values())==n
    m=n-counts["timeout"]
    return dict(n=n,**counts,win_pct=100*counts["win"]/n,loss_pct=100*counts["loss"]/n,
        timeout_pct=100*counts["timeout"]/n,conditional=100*counts["win"]/m if m else None,
        mean_reward=(counts["win"]-counts["loss"])/n,mean_steps=sum(int(r["steps"]) for r in rows)/n)


def policy(tag,step):
    if tag=="teacher":return None,"L3-fight"
    path=BC/"final.pt" if tag=="bc" else OUT/tag/"checkpoints"/f"{step}.pt"
    ck=torch.load(path,weights_only=True,map_location="cpu")
    if tag!="bc":
        assert ck["steps"]==step and ck["config"]["tag"]==tag and ck["config"]["bc"]==sha(BC/"final.pt")
    net=Sampler(29,101)
    restore(net,ck)
    net.actor.eval()
    return net,sha(path)


def verify(rows,tag,step,split,mode,key,start):
    for i,r in enumerate(rows):
        assert (r["tag"],int(r["step"]),r["mode"],int(r["scene"]))==(tag,step,mode,start+i)
        assert r["split"]==split and r["key"]==key
        check_outcome({**r,"team_return":r["reward"]})
        assert float(r['reward'])==POINTS[r["result"]]


@torch.inference_mode()
def play(env,net,key,tag,step,seed,mode,split):
    obs,s=env.reset(seed)
    digest=fingerprint(s)
    rng=random.Random(seed+70_000_000)
    torch.manual_seed(50_000_000+seed)
    total=0.
    while not env.result:
        if net is None:a=teacher(env,rng)
        elif mode=="greedy":a=greedy(net,obs)
        else:a=net.act(obs,s)[0]
        obs,s,r,done=env.step(a)
        if not done:assert r==0.
        total+=r
    return dict(tag=tag,step=step,scene=seed,mode=mode,split=split,initial=digest,key=key,
        result=env.result,steps=env.steps,reward=total,blue_alive=env.alive_agents,red_alive=env.alive_opps)


def evaluate(tag,step,split):
    folder=OUT/tag/split
    folder.mkdir(exist_ok=True,parents=True)
    start,n=SPLITS[split]
    net,key=policy(tag,step)
    env=Terminal()
    stats={}
    for mode in (("script",) if tag=="teacher" else MODES):
        path=folder/f"{step}_{mode}.csv"
        tick=time.monotonic()
        if path.is_file():rows=records(path)
        else:
            rows=[]
            scratch=folder/"blocks"
            scratch.mkdir(exist_ok=True)
            for i in range(0,n,50):
                f=scratch/f"{step}_{mode}_{i}.csv"
                if f.exists():q=records(f)
                else:
                    q=[play(env,net,key,tag,step,j,mode,split) for j in range(start+i,start+i+50)]
                    verify(q,tag,step,split,mode,key,start+i)
                    atomic(f,q,write_rows)
                assert len(q)==50
                rows+=q
                if (OUT/"PAUSE").exists():raise SystemExit("paused")
            atomic(path,rows,write_rows)
        assert len(rows)==n
        verify(rows,tag,step,split,mode,key,start)
        stats[mode]=summary(rows)
        print(tag,step,split,mode,round(stats[mode]["win_pct"],2),round(stats[mode]["timeout_pct"],2),
              round(time.monotonic()-tick,1),"s",flush=True)
    save_json(folder/f"{step}.json",stats)
    return stats


def run(tag):
    torch.set_num_threads(1)
    if tag in ("bc","teacher"):
        if tag=="bc":wait_bc()
        evaluate(tag,0,"validation")
        evaluate(tag,0,"test")
        print("complete",tag,flush=True)
        return
    folder=OUT/tag
    until=time.monotonic()+12*3600
    while True:
        if time.monotonic()>until:raise TimeoutError(tag)
        if (OUT/"PAUSE").exists() or (folder/"PAUSE").exists():return
        complete=folder/"complete.json"
        finished=complete.is_file()
        ticks=sorted(int(p.stem) for p in (folder/"checkpoints").glob("*.pt") if int(p.stem)>0)
        for t in ticks:
            if not (folder/"validation"/f"{t}.json").exists():evaluate(tag,t,"validation")
        if finished:
            last=json.loads(complete.read_text())["step"]
            assert last==max(ticks)
            # Predeclared common score: mean of stochastic and deterministic win rates.
            def score(t):
                q=json.loads((folder/"validation"/f"{t}.json").read_text())
                return sum(q[m]["win"] for m in MODES)
            best=max(ticks,key=score)
            save_json(folder/"selection.json",dict(best=best,last=last,score=score(best)/4))
            for t in sorted({best,last}):evaluate(tag,t,"test")
            print("complete",tag,best,last,flush=True)
            return
        time.sleep(10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tag",required=True)
    run(p.parse_args().tag)
