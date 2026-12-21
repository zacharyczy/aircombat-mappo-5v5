"""Short, single-process MAPPO runs and independent evaluation from a checkpoint."""
from time import perf_counter
started = perf_counter()
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from combat import Combat, ROOT
from mappo import MAPPO


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def restore(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    env = Combat(ck["config"]["n"])
    model = MAPPO(env.obs_dim, env.state_dim)
    for key in ("actor", "critic"):
        net = getattr(model, key)
        net.load_state_dict(ck[key])
        net.eval()
    return model, env, ck["config"]


def evaluate(model, env, count, out, label, replay=False):
    start = perf_counter()
    rows = []
    for seed in range(1_000_000, 1_000_000+count):
        obs, state = env.reset(seed)
        digest = hashlib.sha256(state.tobytes()).hexdigest()[:16]
        capture = replay and seed == 1_000_000
        frames = [env.frame()] if capture else []
        score = 0.
        while not env.result:
            actions, _, _ = model.act(obs, state, deterministic=True)
            obs, state, reward, _ = env.step(actions)
            score += reward
            if capture:
                frames.append(env.frame())
        if capture:
            dump(out/"replay.json", dict(seed=seed, result=env.result, n=env.n, frames=frames))
        rows.append(dict(seed=seed, opponent_seed=seed+10_000_000, initial_hash=digest,
                         result=env.result, steps=env.steps, team_return=score,
                         blue_alive=env.alive_agents, red_alive=env.alive_opps))
    write_rows(out/f"{label}.csv", rows)
    result = {k: sum(r["result"] == k for r in rows) for k in ("win","draw","loss","timeout")}
    result.update(win_rate=result["win"]/count, mean_return=np.mean([r["team_return"] for r in rows]),
                  mean_steps=np.mean([r["steps"] for r in rows]), seconds=perf_counter()-start)
    print(label, result, flush=True)
    return result, rows


def parameters(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.evaluate:
        model, env, config = restore(args.evaluate)
        evaluate(model, env, config["eval_episodes"], out, "recheck", replay=True)
        return
    if (out/"final.pt").exists():
        raise FileExistsError("Choose a new --out directory to preserve the saved run")
    env = Combat(args.n)
    model = MAPPO(env.obs_dim, env.state_dim)
    config = dict(n=args.n, steps=args.steps, seed=args.seed, rollout=args.rollout,
                  eval_episodes=args.eval_episodes, horizon=env.args.horizon, level=3,
                  obs_dim=env.obs_dim, state_dim=env.state_dim, python=platform.python_version(),
                  torch=str(torch.__version__), device="cpu", threads=1,
                  upstream="d5a23f24bbb3797bb62780f6ac905f78aadbd3b5", mpe="be7482db854492ba503af07412f3967cc515f3df",
                  source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                 for name in ("train.py","combat.py","mappo.py","headless.patch")})
    dump(out/"config.json",config)
    init_s = perf_counter()-started
    previous = {k: parameters(getattr(model,k)) for k in ("actor","critic")}
    before, initial = evaluate(model, env, args.eval_episodes, out, "before")
    rng = np.random.default_rng(args.seed)
    reset = lambda: env.reset(int(rng.integers(0, 1_000_000)))
    obs, state = reset()
    counts = np.zeros(args.n, dtype=np.int64)
    history, episodes = [], []
    score = 0.
    sample_s = update_s = 0.
    steps = 0
    while steps < args.steps:
        start = perf_counter()
        samples = []
        for _ in range(min(args.rollout, args.steps-steps)):
            actions, logp, v = model.act(obs,state)
            nxt, ns, reward, done = env.step(actions)
            samples.append((obs,state,actions,logp,v,reward,done))
            steps += 1
            score += reward
            if done:
                episodes.append(dict(step=steps, length=env.steps, team_return=score, result=env.result))
                score = 0.
                obs, state = reset()
            else:
                obs, state = nxt, ns
        batch = {k: np.asarray(v) for k,v in zip(
            ("obs","state","actions","logp","value","reward","done"),zip(*samples))}
        counts += batch["obs"][:,:,-1].sum(axis=0).astype(np.int64)
        last = 0. if batch["done"][-1] else model.value(state)
        sample_s += perf_counter()-start
        start = perf_counter()
        metrics = model.update(batch,last)
        update_s += perf_counter()-start
        history.append(dict(steps=steps, episodes=len(episodes), mean_step_reward=float(batch["reward"].mean()),
                            **metrics, **{f"valid_{i+1}":int(c) for i,c in enumerate(counts)}))
        print(f"{steps} steps, {len(episodes)} completed episodes, {steps/(sample_s+update_s):.1f} steps/s",flush=True)
    write_rows(out/"updates.csv",history)
    if episodes:
        write_rows(out/"episodes.csv",episodes)
    changes = {k: float((parameters(getattr(model,k))-v).norm()) for k,v in previous.items()}
    if min(counts) <= 0 or not all(np.isfinite(x) and x > 0 for x in changes.values()):
        raise RuntimeError("Missing samples or invalid parameter update")
    torch.save(dict(config=config, actor=model.actor.state_dict(), critic=model.critic.state_dict()),out/"final.pt")
    loaded, ev, _ = restore(out/"final.pt")
    for key in previous:
        torch.testing.assert_close(parameters(getattr(loaded,key)),parameters(getattr(model,key)),rtol=0,atol=0)
    after, final = evaluate(loaded,ev,args.eval_episodes,out,"after",replay=True)
    if [r["initial_hash"] for r in initial] != [r["initial_hash"] for r in final]:
        raise RuntimeError("Paired scenarios mismatched")
    speed = steps/(sample_s+update_s)
    summary = dict(config=config, before=before, after=after, valid_samples=counts.tolist(),
                   episodes=len(episodes), updates=len(history), parameter_delta_l2=changes,
                   init_s=init_s, sampling_s=sample_s, optimization_s=update_s, joint_steps_s=speed,
                   estimate_seconds={str(t):t/speed for t in (50_000,100_000)},
                   total_s=perf_counter()-started)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,choices=(2,5),default=5)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=8192)
    p.add_argument("--rollout",type=int,default=512)
    p.add_argument("--eval-episodes",type=int,default=20)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--evaluate",type=Path)
    args=p.parse_args()
    if min(args.steps,args.rollout,args.eval_episodes)<1:
        p.error("Step counts and evaluation episodes must be positive")
    run(args)

