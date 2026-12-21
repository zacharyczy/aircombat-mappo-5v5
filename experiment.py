"""Long-run driver. Persist snapshots at rollout boundaries for separate evaluation."""
from time import perf_counter
start_time = perf_counter()
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from combat import Combat, ROOT
from mappo import MAPPO
from train import dump, evaluate, parameters, restore, write_rows


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    snapshots = out / "checkpoints"
    snapshots.mkdir()
    env = Combat(5)
    model = MAPPO(env.obs_dim, env.state_dim)
    rng = np.random.default_rng(args.seed)
    config = dict(n=5, steps=args.steps, seed=args.seed, rollout=512,
                  eval_episodes=20, horizon=env.args.horizon, level=3,
                  obs_dim=env.obs_dim, state_dim=env.state_dim, python=platform.python_version(),
                  torch=str(torch.__version__), device="cpu", threads=1,
                  upstream="d5a23f24bbb3797bb62780f6ac905f78aadbd3b5",
                  mpe="be7482db854492ba503af07412f3967cc515f3df",
                  source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                 for name in ("experiment.py","train.py","combat.py","mappo.py","headless.patch")})
    steps, counts = 0, np.zeros(5,dtype=np.int64)
    history, episodes = [], []
    replay_actions = []
    episode_seed = int(rng.integers(0,1_000_000))
    if args.resume:
        old = torch.load(args.resume, map_location="cpu", weights_only=True)
        for key in ("source_sha256","seed","rollout","level","n","horizon"):
            if old["config"][key] != config[key]:
                raise ValueError(f"Incompatible checkpoint: {key}")
        for key in ("actor", "critic", "actor_optimizer", "critic_optimizer"):
            getattr(model,key).load_state_dict(old[key])
        steps = old["config"]["steps"]
        if steps >= args.steps:
            raise ValueError("Target must exceed checkpoint step")
        config["resumed_from_step"] = steps
        counts = np.asarray(old["counts"],dtype=np.int64)
        history, episodes = old["history"], old["episodes"]
        replay_actions = old["actions"]
        episode_seed = old["episode_seed"]
        rng.bit_generator.state = old["reset_rng"]
        torch.set_rng_state(old["torch_rng"])
    dump(out/"config.json",config)
    previous = {k:parameters(getattr(model,k)) for k in ("actor","critic")}
    first_step = steps
    init_s = perf_counter()-start_time
    before, initial = evaluate(model,env,20,out,"before")
    obs,state = env.reset(episode_seed)
    score = 0.
    for a in replay_actions:
        obs,state,reward,done = env.step(np.asarray(a))
        score += reward
        if done:
            raise ValueError("Unexpected end while reconstructing episode")
    if args.resume:
        np.testing.assert_array_equal(state,old["state"])
    sample_s = update_s = 0.
    while steps < args.steps:
        start = perf_counter()
        samples = []
        prior_steps = steps
        for _ in range(min(config["rollout"], args.steps-steps)):
            actions,logp,v = model.act(obs,state)
            nxt,ns,reward,done = env.step(actions)
            samples.append((obs,state,actions,logp,v,reward,done))
            replay_actions.append(actions.tolist())
            steps += 1
            score += reward
            if done:
                episodes.append(dict(step=steps,length=env.steps,team_return=float(score),
                                     result=env.result,seed=episode_seed,blue=env.alive_agents,red=env.alive_opps))
                score = 0.
                episode_seed = int(rng.integers(0,1_000_000))
                obs,state = env.reset(episode_seed)
                replay_actions = []
            else:
                obs,state = nxt,ns
        batch = {k:np.asarray(v) for k,v in zip(
            ("obs","state","actions","logp","value","reward","done"),zip(*samples))}
        counts += batch["obs"][:,:,-1].sum(axis=0).astype(np.int64)
        last = 0. if batch["done"][-1] else model.value(state)
        sample_s += perf_counter()-start
        start = perf_counter()
        metrics = model.update(batch,last)
        update_s += perf_counter()-start
        history.append(dict(steps=steps,episodes=len(episodes),mean_step_reward=float(batch["reward"].mean()),
                            **metrics, **{f"valid_{i+1}":int(c) for i,c in enumerate(counts)}))
        if steps//args.interval > prior_steps//args.interval or steps==args.steps or steps==8192:
            write_rows(out/"updates.csv",history)
            if episodes:
                write_rows(out/"episodes.csv",episodes)
            path = out/"final.pt" if steps==args.steps else snapshots/f"{steps}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(dict(config={**config,"steps":steps},actor=model.actor.state_dict(),
                            critic=model.critic.state_dict()),tmp)
            tmp.replace(path)
            print(f"{steps} steps, {len(episodes)} episodes, {(steps-first_step)/(sample_s+update_s):.1f} steps/s",flush=True)
    changes = {k:float((parameters(getattr(model,k))-v).norm()) for k,v in previous.items()}
    if min(counts)<=0 or not all(np.isfinite(x) and x>0 for x in changes.values()):
        raise RuntimeError("Invalid parameter update")
    torch.save(dict(config=config,actor=model.actor.state_dict(),critic=model.critic.state_dict(),
                    actor_optimizer=model.actor_optimizer.state_dict(),critic_optimizer=model.critic_optimizer.state_dict(),
                    counts=counts.tolist(),history=history,episodes=episodes,actions=replay_actions,
                    episode_seed=episode_seed,reset_rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),state=state.tolist()),out/"resume.pt")
    loaded,ev,_ = restore(out/"final.pt")
    for key in previous:
        torch.testing.assert_close(parameters(getattr(loaded,key)),parameters(getattr(model,key)),rtol=0,atol=0)
    after,final = evaluate(loaded,ev,20,out,"after",replay=True)
    if [r["initial_hash"] for r in initial] != [r["initial_hash"] for r in final]:
        raise RuntimeError("Paired scenarios mismatched")
    summary = dict(config=config,before=before,after=after,valid_samples=counts.tolist(),
                   episodes=len(episodes),updates=len(history),parameter_delta_l2=changes,
                   init_s=init_s,sampling_s=sample_s,optimization_s=update_s,
                   joint_steps_s=(steps-first_step)/(sample_s+update_s),total_s=perf_counter()-start_time)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=100000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--interval",type=int,default=10000)
    p.add_argument("--resume",type=Path)
    args=p.parse_args()
    if min(args.steps,args.interval)<1:
        p.error("steps and interval must be positive")
    run(args)
