"""Validate the extended training against the published 500k prefix and fixed evaluations."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from combat import Combat,ROOT
from audit import check_outcome,require
from extend import END,OUT,SEEDS
from evaluate import records,sha
from win_curves import data


def read(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def validate(root):
    torch.set_num_threads(1)
    print("Verifying continuation and recovery states")
    for seed in SEEDS:
        source=ROOT/"results"/f"seed_{seed}"
        folder=root/f"seed_{seed}"
        local=read(folder/"resume.pt")
        final=read(folder/"final.pt")
        cfg=json.loads((folder/"config.json").read_text(encoding="utf-8"))
        require(final["config"]==cfg==local["config"],seed)
        require((cfg["seed"],cfg["steps"],cfg["resumed_from_step"])==(seed,END,500000),cfg)
        require(all(sha(ROOT/k)==v for k,v in cfg["source_sha256"].items()),seed)
        for net in ("actor","critic"):
            require(all(torch.equal(v,local[net][k]) for k,v in final[net].items()),net)
            require(len(local[net+"_optimizer"]["state"])>0,net)
        for k,f in (("history","updates.csv"),("episodes","episodes.csv")):
            base=records(source/f)
            table=records(folder/f)
            require(table[:len(base)]==base,seed)
            require(table==[{k:str(v) for k,v in r.items()} for r in local[k]],f)
        history=local["history"]
        expected=[*range(512,100000,512),100000,*range(100512,500000,512),500000,
                  *range(500512,END,512),END]
        require([r["steps"] for r in history]==expected,seed)
        require(np.isfinite([[float(v) for v in r.values()] for r in history]).all(),seed)
        require(history[-1]["episodes"]==len(local["episodes"]),seed)
        require([history[-1][f"valid_{k}"] for k in range(1,6)]==local["counts"],seed)
        end=0
        rng=np.random.default_rng(seed)
        for r in local["episodes"]:
            check_outcome(r)
            end+=r["length"]
            require(r["step"]==end and r["seed"]==int(rng.integers(0,1000000)),r)
        require(local["episode_seed"]==int(rng.integers(0,1000000)),seed)
        require(local["reset_rng"]==rng.bit_generator.state,seed)
        env=Combat(5)
        _,state=env.reset(local["episode_seed"])
        for a in local["actions"]:
            _,state,_,done=env.step(np.asarray(a))
            require(not done,seed)
        np.testing.assert_array_equal(state,local["state"])
        require(env.steps+end==END,seed)
        print(seed,len(history),"updates",len(local["episodes"]),"complete episodes")
    rows=data(root,END,False)
    n=sum(r["all_games"] for r in rows if r["train_seed"]=="pooled")
    require(n==41*400+3*800,n)
    print(n,"evaluation episodes verified across all stages")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    validate(p.parse_args().root)
