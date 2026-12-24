"""5v5 imitation -> MAPPO, 4 independent rollout lanes, terminal reward only.
No optimizer state, examples or actions are transferred from another RL run.
Adapted PPO objective from mappo.py (third_party/MAPPO_LICENSE).
"""
import argparse,hashlib,json,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from il_demo import OUT,ROOT,save_json
from il_clone import BC
from long_runtime import FastEnv,Sampler
from mappo import gae
from extend import save,atomic
from train import write_rows
from evaluate import sha

POINTS={"win":1.,"loss":-1.,"draw":0.,"timeout":0.,None:0.}
RUNS=dict.fromkeys(('base','short','long','learn'),8192)
FILES=("il_demo.py","il_clone.py","il_finetune.py","mappo.py","long_runtime.py","combat.py","reward_env.py",
       "upstream/envs/env_base.py","upstream/envs/env_hetero.py","upstream/warsim/simulator/ac1.py",
       "upstream/warsim/simulator/ac2.py","upstream/warsim/simulator/cmano_simulator.py","upstream/warsim/simulator/rocket_unit.py")
END=500000
FREQ=524288
SEED=42
LANES=4


import copy,random
from mappo import mlp,ACTION_SIZES
from torch.nn.functional import one_hot

DEPTH={'base':0,'learn':0,'short':1,'long':5}
OUT=ROOT/'runs/air_cf500'
FILES=FILES+('air_cf.py',)


def branch(env,net,obs,state,a,agent,depth,seed):
    # Isolate the actual trajectory, including global Python and tensor RNG streams.
    py=random.getstate()
    ts=torch.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(seed)
        b=copy.deepcopy(env)
        alt=a.copy()
        alt[agent]=net.act(obs,state)[0][agent]
        changed=int(np.any(a[agent]!=alt[agent]))
        for h in range(1,depth+1):
            if h>1:alt=net.act(o,s)[0]
            o,s,r,done=b.step(alt)
            if done:return r,h,changed
        return net.value(s),h,changed
    finally:
        random.setstate(py)
        torch.set_rng_state(ts)


def q_update(net,obs,state,a,g,live):
    # Other agents' joint one-hot actions are observed, own action is masked.
    # Additive residual over the valid categorical heads enables exact marginalization.
    z=torch.cat([one_hot(a[:,:,i].long(),k) for i,k in enumerate(ACTION_SIZES)],-1).float()
    z*=live[...,None]
    z[:,:,24:]*=obs[:,:,-2,None]
    b,i=live.nonzero(as_tuple=True)
    z=z[b].clone()
    z[torch.arange(len(b)),i]=0
    x=torch.cat((state[b],z.flatten(1),one_hot(i,5).float()),1)
    valid=obs[live][:,-2,None]
    mask=torch.ones((len(b),26))
    mask[:,24:]=valid
    with torch.no_grad():
        probs=torch.cat([v.softmax(-1) for v in net.actor(obs[live]).split(ACTION_SIZES,-1)],-1)
        offset=(net.q(x)*mask*probs).sum(-1)
    factual=torch.cat([one_hot(t.long(),k) for t,k in zip(a[live].T,ACTION_SIZES)],-1)*mask
    for _ in range(5):
        loss=((net.q(x)*factual).sum(-1)-g[b]).square().mean()
        net.qopt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.q.parameters(),.5,error_if_nonfinite=True)
        net.qopt.step()
    return offset

class Terminal(FastEnv):
    def step(self,a):
        obs,s,_,done=super().step(a)
        return obs,s,POINTS[self.result],done


def fingerprint(state):
    return hashlib.sha256(state.tobytes()).hexdigest()[:20]


def weights(net):
    return {k:getattr(net,k).state_dict() for k in ("actor","critic")}


def restore(net,d,full=False):
    for k in (("actor","critic","actor_optimizer","critic_optimizer") if full else ("actor","critic")):
        getattr(net,k).load_state_dict(d[k])


def initial_lane(i):
    return dict(seed=5_000_000+i,actions=[],rng=None,digest=None,finished=0)


_worker=None
@torch.inference_mode()
def collect(i,context,size,params,depth,start):
    global _worker
    if _worker is None:
        torch.set_num_threads(1)
        with torch.inference_mode(False):_worker=(Terminal(5),Sampler(29,101))
    env,net=_worker
    restore(net,params)
    scene=context['seed']
    replay=context['actions'].copy()
    obs,s=env.reset(scene)
    for action in replay:
        obs,s,r,done=env.step(np.asarray(action))
        assert not done and r==0
    if context['digest'] is not None:assert fingerprint(s)==context['digest']
    if context['rng'] is None:torch.manual_seed(SEED+3000+i)
    else:torch.set_rng_state(context['rng'])
    x=np.empty((size,5,29),np.float32)
    state=np.empty((size,101),np.float32)
    actions=np.empty((size,5,4),np.uint8)
    logp=np.empty((size,5),np.float32)
    values=np.zeros(size+1,np.float32)
    rew=np.zeros(size,np.float32)
    ends=np.zeros(size,bool)
    episodes=[]
    offset=np.zeros((size,5),np.float32)
    credit=count=spent=changed=0
    rng=random.Random(84000000+start+i)
    phase=rng.randrange(4)
    for j in range(size):
        a,lp,v=net.act(obs,s)
        x[j],state[j],actions[j],logp[j],values[j]=obs,s,a,lp,v
        if depth:
            if j%4==phase:credit+=1
            if credit>=depth or (credit and size-j<=10):
                agent=rng.choice(np.flatnonzero(obs[:,-1]>.5).tolist())
                val,h,diff=branch(env,net,obs,s,a,agent,min(credit,depth),rng.randrange(2**48))
                offset[j,agent]=val-v
                credit-=h
                count+=1
                spent+=h
                changed+=diff
        replay.append(a.tolist())
        obs,s,rew[j],ends[j]=env.step(a)
        if ends[j]:
            assert rew[j]==POINTS[env.result] and len(replay)==env.steps
            episodes.append((j,scene,env.steps,env.result,env.kills,env.deaths))
            replay=[]
            scene+=LANES
            assert scene<7000000
            obs,s=env.reset(scene)
    if not ends[-1]:values[-1]=net.value(s)
    adv,ret=gae(rew,values,ends,gamma=1.,lam=1.)
    assert np.isfinite(ret).all()
    if episodes:
        assert np.allclose(ret[:episodes[0][0]+1],rew[episodes[0][0]],atol=1e-4)
    ctx=dict(seed=scene,actions=replay,rng=torch.get_rng_state(),digest=fingerprint(s),
             finished=context["finished"]+len(episodes))
    assert not credit and spent==(size//4 if depth else 0)
    return (x,state,actions,logp,adv,ret,offset),episodes,ctx,(count,spent,changed)


def update(net,pieces):
    # Equivalent to MAPPO.update with per-lane GAE and memory-bounded gradient accumulation.
    obs,state,a,old,g,targets,offset=[torch.from_numpy(np.concatenate(q)) for q in zip(*pieces)]
    live=obs[:,:,-1]>.5
    correction=q_update(net,obs,state,a,g,live) if hasattr(net,'q') else offset[live]
    scale=g.std(unbiased=False)+1e-5
    g=(g-g.mean())/scale
    g=g[:,None].expand_as(live)[live]-correction/scale
    obs,a,old=obs[live],a[live].long(),old[live]
    n=len(g)
    metrics=[]
    for epoch in range(net.ppo_epochs):
        net.actor_optimizer.zero_grad(set_to_none=True)
        p=h=kl=0.
        for j in range(0,n,12288):
            idx=slice(j,j+12288)
            _,lp,ent=net._policy_stats(obs[idx],a[idx])
            delta=lp-old[idx]
            ratio=delta.exp()
            if epoch==0 and float(delta.detach().abs().max())>.002:raise ValueError("off-policy batch")
            clipped=ratio.clamp(1-net.clip_ratio,1+net.clip_ratio)
            policy=-torch.minimum(ratio*g[idx],clipped*g[idx]).sum()/n
            entropy=ent.sum()/n
            (policy-net.entropy_coef*entropy).backward()
            p+=float(policy.detach())
            h+=float(entropy.detach())
            kl+=float((ratio.detach()-1-delta.detach()).sum())/n
        nn.utils.clip_grad_norm_(net.actor.parameters(),net.max_grad_norm,error_if_nonfinite=True)
        net.actor_optimizer.step()
        net.critic_optimizer.zero_grad(set_to_none=True)
        val=(net.critic(state).squeeze(-1)-targets).square().mean()
        val.backward()
        nn.utils.clip_grad_norm_(net.critic.parameters(),net.max_grad_norm,error_if_nonfinite=True)
        net.critic_optimizer.step()
        metrics.append((p,h,kl,float(val.detach())))
    if not np.isfinite(metrics).all():raise FloatingPointError(metrics)
    return dict(live=n,offset_rms=correction.square().mean().sqrt().item(),**dict(zip(("policy","entropy","approx_kl","value_loss"),map(float,np.mean(metrics,axis=0)))))


def marker(step):
    return step in (0,65536,131072,262144,END) or step%49152==0


def wait_bc():
    deadline=time.monotonic()+7200
    while not (BC/"complete.json").exists():
        if (OUT/"PAUSE").exists():raise SystemExit("Pause")
        if time.monotonic()>deadline:raise TimeoutError("BC not ready")
        time.sleep(5)
    assert sha(BC/"final.pt")==json.loads((BC/"complete.json").read_text())["sha"]


def batch_step(pool,net,contexts,n,tag,start):
    assert n%LANES==0
    params=weights(net)
    jobs=[pool.submit(collect,i,c,n//LANES,params,DEPTH[tag],start) for i,c in enumerate(contexts)]
    pieces,eps,nextctx,counts=zip(*(job.result() for job in jobs))
    metrics=update(net,pieces)
    metrics.update(zip(('branches','extra','changed'),map(sum,zip(*counts))))
    return list(nextctx),eps,metrics


def run(tag,limit,deadline):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    wait_bc()
    size=RUNS[tag]
    folder=OUT/tag
    snapshots=folder/"checkpoints"
    snapshots.mkdir(exist_ok=True,parents=True)
    latest=folder/"resume.pt"
    cfg=dict(tag=tag,lanes=LANES,rollout=size,seed=SEED,n=5,horizon=300,level=3,teacher="L3 fight only",
        opponent="L3 default",gamma=1.,lam=1.,reward={k:v for k,v in POINTS.items() if k is not None},
        bc=sha(BC/"final.pt"),source={k:sha(ROOT/k) for k in FILES},epochs=5,clip=.2,entropy=.01,lr=.0003)
    net=Sampler(29,101)
    if tag=="learn":
        net.q=mlp(236,26,0.)
        net.qopt=torch.optim.Adam(net.q.parameters(),lr=.0003,eps=1e-5)
    step=0
    contexts=[initial_lane(i) for i in range(LANES)]
    history=[]
    if latest.exists():
        ck=torch.load(latest,weights_only=True,map_location="cpu")
        assert cfg==ck["config"]
        restore(net,ck,True)
        if tag=='learn':
            net.q.load_state_dict(ck['q'])
            net.qopt.load_state_dict(ck['qopt'])
        contexts,step,history=ck["contexts"],ck["steps"],ck["history"]
    else:
        restore(net,torch.load(BC/"final.pt",weights_only=True,map_location="cpu"))
        assert not (folder/"config.json").exists()
    save_json(folder/"config.json",cfg)
    (folder/"episodes").mkdir(exist_ok=True)
    previous=history[-1]["wall"] if history else 0.
    initial=step
    tick=time.monotonic()
    def snapshot():
        return dict(config=cfg,steps=step,**weights(net),**(dict(q=net.q.state_dict(),qopt=net.qopt.state_dict()) if tag=='learn' else {}))
    if step==0:save(snapshots/"0.pt",snapshot())
    print(tag,"start",step,size,flush=True)
    reason="steps"
    with ProcessPoolExecutor(max_workers=LANES) as pool:
        while step<limit:
            if (OUT/"PAUSE").exists() or (folder/"PAUSE").exists():
                reason="paused";break
            if time.time()>=deadline or (OUT/"FINISH").exists() or (folder/"FINISH").exists():
                reason="time_or_finish";break
            n=min(size,limit-step)
            contexts,eps,stats=batch_step(pool,net,contexts,n,tag,step)
            stats['wall']=time.monotonic()-tick+previous
            rows=[]
            for i,group in enumerate(eps):
                for j,key,length,res,kills,deaths in group:
                    rows.append(dict(step=step+LANES*j+i+1,lane=i,scene=key,length=length,result=res,
                                     reward=POINTS[res],kills=kills,deaths=deaths))
            step+=n
            rows.sort(key=lambda r:r["step"])
            atomic(folder/"episodes"/f"{step}.csv",rows,write_rows)
            history.append(dict(step=step,**stats,**{e:sum(r["result"]==e for r in rows) for e in ("win","loss","draw","timeout")}))
            save(latest,dict(**snapshot(),actor_optimizer=net.actor_optimizer.state_dict(),
                   critic_optimizer=net.critic_optimizer.state_dict(),contexts=contexts,history=history))
            if marker(step) or step==limit:
                save(snapshots/f"{step}.pt",snapshot())
            if step%65536==0 or marker(step) or step==limit or len(history)==1:
                atomic(folder/"updates.csv",history,write_rows)
                print(tag,step,round((step-initial)/(time.monotonic()-tick),1),"steps/s",
                      "last W L T",history[-1]["win"],history[-1]["loss"],history[-1]["timeout"],flush=True)
    if step:
        atomic(folder/"updates.csv",history,write_rows)
        if reason!="paused":
            if not (snapshots/f"{step}.pt").exists():save(snapshots/f"{step}.pt",snapshot())
            save(folder/"final.pt",snapshot())
            save_json(folder/"complete.json",dict(step=step,reason=reason,updates=len(history),seconds=previous+time.monotonic()-tick))
    print(tag,reason,step,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tag",required=True,choices=RUNS)
    p.add_argument("--limit",type=int,default=END)
    p.add_argument("--deadline",type=float,default=float("inf"))
    a=p.parse_args()
    run(a.tag,a.limit,a.deadline)





