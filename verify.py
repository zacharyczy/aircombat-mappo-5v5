"""Check a clone by replaying one complete scenario per stored evaluation group."""
import argparse
import hashlib
from pathlib import Path

import torch
from audit import check_evaluations, require
from combat import Combat
from evaluate import ROOT, SEEDS, records, path_for, load_model


@torch.inference_mode()
def verify(root,seed=None):
    torch.set_num_threads(1)
    env=Combat(5)
    n=0
    for group in check_evaluations(root):
        s, step, split=group["seed"],group["step"],group["split"]
        if seed is not None and s!=seed:
            continue
        folder=root/f"seed_{s}"
        net,_=load_model(env,s,step,path_for(folder,step))
        row=records(folder/split/f"{step}.csv")[0]
        obs,state=env.reset(int(row["seed"]))
        context=(s,step,split)
        require(hashlib.sha256(state.tobytes()).hexdigest()[:20]==row["initial_hash"],context)
        score=0.
        while not env.result:
            a,_,_=net.act(obs,state,deterministic=True)
            obs,state,reward,_=env.step(a)
            score+=reward
        require((env.result,env.steps,env.alive_agents,env.alive_opps)==(
            row["result"],int(row["steps"]),int(row["blue_alive"]),int(row["red_alive"])),context)
        require(abs(score-float(row["team_return"]))<1e-7,context)
        n+=1
    print(n,"full first episodes replayed successfully with MAPPO.act")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT/"results")
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    verify(args.root,args.seed)
