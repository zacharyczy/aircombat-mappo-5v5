"""Decompose scores on the identical previously evaluated episodes, without training."""
from argparse import ArgumentParser
from collections import Counter
import torch
import numpy as np
from combat import Combat,ROOT
from evaluate import records,load_model,greedy,path_for,SEEDS
from train import write_rows
from extend import OUT,END


class Trace(Combat):
    def _combat_rewards(self,events,opp_stats=None,mode="LowLevel"):
        for ev in events:
            a,b=ev.unit_killer.id,ev.unit_destroyed.id
            self.events[("blue" if b<=self.n else "red")+("_friendly" if (a<=self.n)==(b<=self.n) else "_opposing")]+=1
        for i in range(1,self.n*2+1):
            if self.sim.unit_exists(i):
                u=self.sim.get_unit(i)
                if not self.map_limits.in_boundary(u.position.lat,u.position.lon):
                    self.events["blue_boundary" if i<=self.n else "red_boundary"]+=1
        out=super()._combat_rewards(events,opp_stats,mode)
        for parts in out[0].values():
            for reward in parts:
                if reward>0:
                    self.positive+=reward
                elif reward<0:
                    self.negative+=reward
        return out


@torch.inference_mode()
def audit(seed,step,root):
    torch.set_num_threads(1)
    env=Trace(5)
    base=(ROOT/"results" if step<=500000 else root)/f"seed_{seed}"
    net,key=load_model(env,seed,step,base/"final.pt" if step==END else path_for(base,step))
    rows=[]
    for rec in records(base/"test"/f"{step}.csv"):
        assert rec["checkpoint"]==key
        obs,state=env.reset(int(rec["seed"]))
        env.events=Counter()
        score=env.negative=env.positive=0.
        zero=0
        last=0
        while not env.result:
            obs,state,r,_=env.step(greedy(net,obs))
            score+=r
            zero+=int(r==0.)
            if r:
                last=env.steps
        assert abs(score-float(rec["team_return"]))<1e-7 and env.steps==int(rec["steps"]) and env.result==rec["result"]
        assert sum(env.events.values())==2*env.n-env.alive_agents-env.alive_opps
        assert abs(score-(env.negative+env.positive))<1e-7
        assert env.negative==-5*env.events["blue_boundary"]-2*(env.events["blue_opposing"]+env.events["blue_friendly"])
        rows.append(dict(train_seed=seed,step=step,seed=rec["seed"],result=env.result,steps=env.steps,
                     team_return=score,positive=env.positive,negative=env.negative,zero=zero,
                     silent_tail=env.steps-last,blue_alive=env.alive_agents,red_alive=env.alive_opps,
                     **{k:env.events[k] for k in ("blue_boundary","blue_opposing","blue_friendly",
                                           "red_boundary","red_opposing","red_friendly")}))
    dest=root/"diagnostic"
    dest.mkdir(exist_ok=True,parents=True)
    write_rows(dest/f"{seed}_{step}.csv",rows)
    print(seed,step,len(rows),"episodes verified",flush=True)


if __name__=="__main__":
    from pathlib import Path
    parser=ArgumentParser()
    parser.add_argument("--seed",type=int,required=True,choices=SEEDS)
    parser.add_argument("--steps",type=int,nargs="+",default=[100000,500000])
    parser.add_argument("--root",type=Path,default=OUT)
    args=parser.parse_args()
    for step in args.steps:
        audit(args.seed,step,args.root)
