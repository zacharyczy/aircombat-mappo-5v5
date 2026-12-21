"""Cross-check rollout logs, evaluation CSVs, checkpoints and resumable state."""
from collections import Counter
import argparse
import json
import math
from statistics import mean
import numpy as np
import torch

from evaluate import ROOT, SEEDS, TARGETS, VALID, TEST, path_for, records, sha, snapshot_step, load_model
from combat import Combat
from train import write_rows


def require(ok, context):
    if not ok:
        raise ValueError(str(context))


def counts(rows):
    c = Counter(r["result"] for r in rows)
    require(set(c)<=set(("win","loss","draw","timeout")), c)
    n = len(rows)
    return dict(episodes=n, **{k:c[k] for k in ("win","loss","draw","timeout")},
                **{k+"_pct":100*c[k]/n for k in ("win","loss","draw","timeout")},
                mean_return=mean(float(r["team_return"]) for r in rows),
                mean_steps=mean(int(r.get("length") or r["steps"]) for r in rows))


def check_outcome(row):
    a,b = (int(row[k]) for k in (("blue","red") if "length" in row else ("blue_alive","red_alive")))
    n = int(row.get("length") or row["steps"])
    require(0<=a<=5 and 0<=b<=5 and 1<=n<=300 and math.isfinite(float(row["team_return"])),row)
    require(row["result"]==("win" if a and not b else "loss" if b and not a else
            "draw" if not a and not b else "timeout" if n==300 else "invalid"),row)


def check_evaluations(root, partial=False):
    metrics=[]
    for split,(start,n) in (("validation",VALID),("test",TEST)):
        reference=None
        for target in (TARGETS if split=="validation" else (100000,500000)):
            step=snapshot_step(target)
            group=[]
            for seed in SEEDS:
                folder=root/f"seed_{seed}"
                file=folder/split/f"{step}.csv"
                if partial and not file.exists():
                    continue
                rows=records(file)
                require(len(rows)==n,file)
                starts=[(int(r["seed"]),r["initial_hash"]) for r in rows]
                if reference is None:
                    reference=starts
                    require([s for s,h in reference]==list(range(start,start+n)),file)
                    require(len(set(h for s,h in reference))==n,file)
                require(starts==reference,file)
                model=path_for(folder,step)
                key=f"init-{seed}" if not step else (rows[0]["checkpoint"] if partial and not model.exists() else sha(model))
                for r in rows:
                    require((int(r["train_seed"]),int(r["step"]),int(r["target"]),r["checkpoint"])==
                            (seed,step,target,key),file)
                    check_outcome(r)
                group.append(dict(split=split,seed=seed,target=target,step=step,**counts(rows)))
            if len(group)==len(SEEDS):
                metrics.extend(group)
    return metrics


def check_train(root):
    torch.set_num_threads(1)
    windows=[]
    for seed in SEEDS:
        folder=root/f"seed_{seed}"
        eps=records(folder/"episodes.csv")
        logs=records(folder/"updates.csv")
        expected=[*range(512,100000,512),100000,*range(100512,500000,512),500000]
        require([int(r["steps"]) for r in logs]==expected,folder)
        require(all(math.isfinite(float(v)) for r in logs for v in r.values()),folder)
        require(0<=500000-int(eps[-1]["step"])<300,folder)
        require(len(eps)==int(logs[-1]["episodes"]),folder)
        rng=np.random.default_rng(seed)
        total=0
        for r in eps:
            check_outcome(r)
            total+=int(r["length"])
            require(total==int(r["step"]) and int(r["seed"])==rng.integers(0,1000000),r)
        for tick in TARGETS[1:]:
            rows=[r for r in eps if tick-50000<int(r["step"])<=tick]
            windows.append(dict(split="train",seed=seed,target=tick,step=tick,**counts(rows)))
        summary=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
        cfg=json.loads((folder/"config.json").read_text(encoding="utf-8"))
        require(summary["config"]==cfg and cfg["resumed_from_step"]==100000 and cfg["rollout"]==512,folder)
        require(summary["updates"]==len(logs) and summary["episodes"]==len(eps),folder)
        for k,h in cfg["source_sha256"].items():
            require(sha(ROOT/k)==h,k)
        env=Combat(5)
        for tick in TARGETS[1:]:
            step=snapshot_step(tick)
            net,_=load_model(env,seed,step,path_for(folder,step))
            if tick not in (100000,500000):
                continue
            path=folder/("resume.pt" if tick==500000 else "resume_100000.pt")
            saved=torch.load(path,map_location="cpu",weights_only=True)
            require(saved["config"]["steps"]==step and saved["config"]["seed"]==seed,path)
            for k in ("actor","critic"):
                require(all(torch.equal(v,saved[k][key]) for key,v in getattr(net,k).state_dict().items()),path)
                opt=k+"_optimizer"
                getattr(net,opt).load_state_dict(saved[opt])
                require(len(saved[opt]["state"])>0,path)
            for key,ref in (("history",logs),("episodes",eps)):
                table=saved[key]
                require(len(table)==sum(int(r["steps" if key=="history" else "step"])<=step for r in ref),path)
                require(all({k:str(v) for k,v in s.items()}==r for s,r in zip(table,ref)),path)
            require(min(saved["counts"])>0 and max(saved["counts"])<=step,path)
            require(saved["counts"]==[saved["history"][-1][f"valid_{i}"] for i in range(1,6)],path)
            obs,state=env.reset(saved["episode_seed"])
            for a in saved["actions"]:
                obs,state,_,done=env.step(np.asarray(a))
                require(not done,path)
            np.testing.assert_array_equal(state,saved["state"])
            require(saved["episodes"][-1]["step"]+env.steps==step,path)
        print(seed,len(logs),"updates",len(eps),"episodes, both resume states verified")
    return windows


def audit(root):
    metrics=check_evaluations(root)
    windows=check_train(root)
    write_rows(root/"metrics.csv",metrics)
    write_rows(root/"training_windows.csv",windows)
    print(len(metrics),"evaluation groups",sum(r["episodes"] for r in metrics),"episodes")
    return metrics,windows


if __name__=="__main__":
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT/"results")
    audit(parser.parse_args().root)
