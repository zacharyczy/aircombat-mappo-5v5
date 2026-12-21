"""Separate evaluator for the 500k to 2M extension, using the original fixed starts."""
from argparse import ArgumentParser
from time import monotonic, sleep
from pathlib import Path
import torch

from combat import Combat, ROOT
from extend import OUT, END, INTERVAL, SEEDS, tick
from evaluate import load_model, run_eval


def run(seed,parent,wait):
    torch.set_num_threads(1)
    env=Combat(5)
    folder=parent/f"seed_{seed}"
    for target in range(500000+INTERVAL,END+1,INTERVAL):
        step=tick(target)
        path=folder/("final.pt" if step==END else f"checkpoints/{step}.pt")
        deadline=monotonic()+wait
        while not path.exists():
            if (parent/"PAUSE").exists():
                return
            if monotonic()>deadline:
                raise FileNotFoundError(path)
            sleep(5)
        if (parent/"PAUSE").exists():
            return
        model,key=load_model(env,seed,step,path)
        for split in (("validation","test") if step==END else ("validation",)):
            run_eval(env,model,key,seed,step,target,split,folder/split)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--seed",type=int,required=True,choices=SEEDS)
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--wait",type=int,default=3600)
    args=p.parse_args()
    run(args.seed,args.root,args.wait)
