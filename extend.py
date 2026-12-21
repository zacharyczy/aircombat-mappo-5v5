"""Continue a plain MAPPO run; save atomically without changing rollout boundaries."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from combat import Combat, ROOT
from mappo import MAPPO
from evaluate import sha, SEEDS
from train import write_rows, dump
from time import monotonic

OUT=ROOT/"runs"/"plain2m"
END=2_000_000
INTERVAL=50_000


def atomic(path, value, writer):
    tmp=path.with_suffix(path.suffix+".tmp")
    writer(tmp,value)
    tmp.replace(path)


def save(path, value):
    atomic(path,value,lambda dest,data: torch.save(data,dest))


def tick(target):
    return target if target==END else 500000+((target-500000+511)//512)*512


def run(seed, parent=OUT, stop_after=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    folder=parent/f"seed_{seed}"
    (folder/"checkpoints").mkdir(exist_ok=True,parents=True)
    latest=folder/"resume.pt"
    source=latest if latest.is_file() else ROOT/f"results/seed_{seed}/resume.pt"
    old=torch.load(source,map_location="cpu",weights_only=True)
    cfg=old["config"]
    assert (cfg["seed"],cfg["level"],cfg["horizon"],cfg["rollout"],cfg["n"])==(seed,3,300,512,5)
    assert all(sha(ROOT/k)==v for k,v in cfg["source_sha256"].items())
    steps=cfg["steps"]
    assert steps==END or (500000<=steps<END and (steps-500000)%512==0)
    if steps==END:
        print(seed,steps,"already complete")
        return
    env=Combat(5)
    model=MAPPO(env.obs_dim,env.state_dim)
    for k in ("actor","critic","actor_optimizer","critic_optimizer"):
        getattr(model,k).load_state_dict(old[k])
    counts=np.asarray(old["counts"],dtype=np.int64)
    rng=np.random.default_rng(seed)
    rng.bit_generator.state=old["reset_rng"]
    torch.set_rng_state(old["torch_rng"])
    history,episodes=old["history"],old["episodes"]
    ep=old["episode_seed"]
    replay=old["actions"]
    obs,state=env.reset(ep)
    score=0.
    for act in replay:
        obs,state,r,done=env.step(np.asarray(act))
        assert not done
        score+=r
    np.testing.assert_array_equal(state,old["state"])
    assert history[-1]["steps"]==steps==episodes[-1]["step"]+len(replay)
    cfg={**cfg,"resumed_from_step":500000,"steps":END}
    atomic(folder/"config.json",cfg,dump)
    print(seed,"restored",steps,"remaining",END-steps,flush=True)
    started=monotonic()
    initial=steps
    while steps<END:
        prior=steps
        samples=[]
        for _ in range(min(512,END-steps)):
            actions,logp,v=model.act(obs,state)
            nxt,ns,reward,done=env.step(actions)
            samples.append((obs,state,actions,logp,v,reward,done))
            replay.append(actions.tolist())
            steps+=1
            score+=reward
            if done:
                episodes.append(dict(step=steps,length=env.steps,team_return=float(score),
                    result=env.result,seed=ep,blue=env.alive_agents,red=env.alive_opps))
                score=0.
                ep=int(rng.integers(0,1_000_000))
                obs,state=env.reset(ep)
                replay=[]
            else:
                obs,state=nxt,ns
        batch={k:np.asarray(v) for k,v in zip(
            ("obs","state","actions","logp","value","reward","done"),zip(*samples))}
        counts+=batch["obs"][:,:,-1].sum(axis=0).astype(np.int64)
        last=0. if batch["done"][-1] else model.value(state)
        metrics=model.update(batch,last)
        history.append(dict(steps=steps,episodes=len(episodes),mean_step_reward=float(batch["reward"].mean()),
                            **metrics,**{f"valid_{i+1}":int(c) for i,c in enumerate(counts)}))
        pause=(parent/"PAUSE").exists() or (stop_after is not None and steps>=stop_after)
        point=steps//INTERVAL>prior//INTERVAL
        if steps//10000>prior//10000 or pause or steps==END:
            lightweight=dict(config={**cfg,"steps":steps},actor=model.actor.state_dict(),
                             critic=model.critic.state_dict())
            if point or steps==END:
                save(folder/"final.pt" if steps==END else folder/"checkpoints"/f"{steps}.pt",lightweight)
            atomic(folder/"updates.csv",history,write_rows)
            atomic(folder/"episodes.csv",episodes,write_rows)
            save(latest,dict(**lightweight,actor_optimizer=model.actor_optimizer.state_dict(),
                critic_optimizer=model.critic_optimizer.state_dict(),counts=counts.tolist(),
                history=history,episodes=episodes,actions=replay,episode_seed=ep,
                reset_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),state=state.tolist()))
            print(seed,steps,len(episodes),"episodes",round((steps-initial)/(monotonic()-started),1),
                  "steps/s", "done" if steps==END else "paused" if pause else "saved",flush=True)
            if pause:
                return


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--seed",type=int,required=True,choices=SEEDS)
    parser.add_argument("--root",type=Path,default=OUT)
    args=parser.parse_args()
    if not (args.root/"PAUSE").exists():
        run(args.seed,args.root)
    else:
        print("Pause marker present, not starting.")
