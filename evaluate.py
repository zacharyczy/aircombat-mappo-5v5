"""Evaluate frozen plain MAPPO policies without touching the training process."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

from combat import Combat
from mappo import MAPPO, ACTION_SIZES
from train import write_rows

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44, 45)
VALID = (7_000_000, 100)
TEST = (8_000_000, 200)
TARGETS = tuple(range(0, 500001, 50000))


def snapshot_step(target):
    """First completed PPO rollout on or after the tick, accounting for the 100k stop."""
    if target in (0,100000,500000):
        return target
    start = 100000 if target>100000 else 0
    return start + ((target-start+511)//512)*512


def records(path):
    with path.open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(env, seed, step, path):
    torch.manual_seed(seed)
    net = MAPPO(env.obs_dim, env.state_dim)
    fingerprint = f"init-{seed}"
    if step:
        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        cfg = checkpoint["config"]
        if (cfg["steps"],cfg["seed"],cfg["n"],cfg["level"],cfg["horizon"]) != (step,seed,5,3,300):
            raise ValueError(f"Wrong run: {path}")
        for key in ("actor","critic"):
            getattr(net,key).load_state_dict(checkpoint[key])
        fingerprint = sha(path)
    net.actor.eval()
    net.critic.eval()
    return net, fingerprint


def greedy(net, obs):
    x = torch.from_numpy(obs)
    alive = x[:,-1]>.5
    parts = net.actor(x[alive]).split(ACTION_SIZES,dim=-1)
    a = torch.zeros((len(x),4), dtype=torch.long)
    a[alive] = torch.stack([z.argmax(-1) for z in parts],dim=1)
    a[x[:,-2]<.5,3] = 0
    return a.numpy()


@torch.inference_mode()
def run_eval(env, net, fingerprint, train_seed, step, target, split, out):
    start,n = VALID if split=="validation" else TEST
    out.mkdir(parents=True,exist_ok=True)
    file = out/f"{step}.csv"
    if file.exists():
        rows=records(file)
        if len(rows)!=n or any(row["checkpoint"]!=fingerprint or int(row["seed"])!=start+i
                    or int(row["step"])!=step or int(row["train_seed"])!=train_seed for i,row in enumerate(rows)):
            raise ValueError(f"Existing output does not match the model or scenarios: {file}")
        return
    rows=[]
    t=time.monotonic()
    for seed in range(start,start+n):
        obs,state=env.reset(seed)
        initial=hashlib.sha256(state.tobytes()).hexdigest()[:20]
        score=0.
        while not env.result:
            a=greedy(net,obs)
            if env.steps==0:
                np.testing.assert_array_equal(net.act(obs,state,deterministic=True)[0],a)
            obs,state,reward,_=env.step(a)
            score+=reward
        rows.append(dict(train_seed=train_seed,target=target,step=step,seed=seed,
            initial_hash=initial,result=env.result,steps=env.steps,team_return=score,
            blue_alive=env.alive_agents,red_alive=env.alive_opps,checkpoint=fingerprint))
    tmp=file.with_suffix(".tmp")
    write_rows(tmp,rows)
    tmp.replace(file)
    print(train_seed,step,split,"wins",sum(r["result"]=="win" for r in rows),"/",n,
          "return",round(np.mean([r["team_return"] for r in rows]),3),
          round(time.monotonic()-t,1),"s",flush=True)


def path_for(folder,step):
    return folder/("final.pt" if step==500000 else f"checkpoints/{step}.pt")


def run(args):
    torch.set_num_threads(1)
    env=Combat(5)
    folder=args.folder or ROOT/"results"/f"seed_{args.seed}"
    out=args.out or ROOT/"runs"/f"eval_{args.seed}"
    for target in args.targets:
        step=snapshot_step(target)
        path=path_for(folder,step)
        if args.previous and 0<step<=100000:
            path=args.previous/("final.pt" if step==100000 else f"checkpoints/{step}.pt")
        deadline=time.monotonic()+args.wait
        while step and not path.is_file():
            if time.monotonic()>deadline:
                raise FileNotFoundError(path)
            time.sleep(5)
        net,fingerprint=load_model(env,args.seed,step,path)
        for split in args.splits:
            if split=="test" and target not in (100000,500000):
                continue
            run_eval(env,net,fingerprint,args.seed,step,target,split,out/split)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--folder",type=Path,help="training output or bundled seed directory")
    p.add_argument("--previous",type=Path,help="separate initial 100k run if resuming")
    p.add_argument("--out",type=Path,help="defaults to runs/eval_SEED")
    p.add_argument("--wait",type=int,default=0,help="seconds per file to wait for live snapshots")
    p.add_argument("--targets",nargs="+",type=int,choices=TARGETS,default=TARGETS)
    p.add_argument("--splits",nargs="+",choices=["validation","test"],default=["validation","test"])
    run(p.parse_args())
