"""Stream the complete 1.5M-step L3 Fight dataset through the unmodified MAPPO actor."""
import time,json
import numpy as np
import torch
from torch.nn import functional as F
from il_demo import DATA,OUT,BLOCK,BLOCKS,save_json
from mappo import MAPPO,ACTION_SIZES
from extend import save,atomic
from train import write_rows
from evaluate import sha

BC=OUT/'bc'
EPOCHS=24
BATCH=1024
SEED=42


def data(index):
    p=DATA/f"{index:03}.npz"
    until=time.monotonic()+7200
    while not p.is_file():
        if (OUT/"PAUSE").exists():raise SystemExit("Pause")
        if time.monotonic()>until:raise TimeoutError(p)
        time.sleep(3)
    with np.load(p) as f:
        x=torch.from_numpy(f["obs"])
        y=torch.from_numpy(f["actions"]).long()
        assert len(x)==len(y)==int(f['live'].sum()) and (index<0 or len(f['live'])==BLOCK)
        return x,y


def loss(actor,x,y,stats=False):
    z=actor(x).split(ACTION_SIZES,dim=1)
    mask=x[:,-2]>.5
    losses=[F.cross_entropy(v,y[:,i]) if i!=3 else F.cross_entropy(v[mask],y[mask,i],reduction="sum")/len(x)
            for i,v in enumerate(z)]
    if not stats:return sum(losses)
    metrics={'nll':float(sum(losses))}
    for i,key in enumerate(("turn","speed","cannon","missile")):
        valid=mask if i==3 else torch.ones_like(mask)
        pred=z[i].argmax(1)[valid]
        truth=y[:,i][valid]
        if i==0:
            pred=(pred-6).sign()
            truth=(truth-6).sign()
        metrics[key+"_acc"]=float((pred==truth).float().mean())
        if i>=2:
            tp=((pred==1)&(truth==1)).sum().item()
            metrics[key+"_recall"]=tp/max(1,(truth==1).sum().item())
            metrics[key+"_precision"]=tp/max(1,(pred==1).sum().item())
    return metrics


def run():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    BC.mkdir(exist_ok=True,parents=True)
    net=MAPPO(29,101)
    opt=torch.optim.Adam(net.actor.parameters(),lr=.001)
    dev=data(-1)
    history=[]
    best=1e9
    start=0
    latest=BC/"resume.pt"
    if latest.exists():
        c=torch.load(latest,map_location="cpu",weights_only=True)
        net.actor.load_state_dict(c["actor"])
        opt.load_state_dict(c["optimizer"])
        history,best,start=c["history"],c["best"],c["epoch"]
    for epoch in range(start+1,EPOCHS+1):
        if (OUT/"PAUSE").exists():return
        tick=time.monotonic()
        torch.manual_seed(240000+epoch)
        rate=.001 if epoch<=12 else (.0005 if epoch<=20 else .0002)
        opt.param_groups[0]["lr"]=rate
        order=list(range(BLOCKS)) if epoch==1 else torch.randperm(BLOCKS).tolist()
        count=0
        for b in order:
            x,y=data(b)
            count+=len(x)
            for ix in torch.randperm(len(x)).split(BATCH):
                obj=loss(net.actor,x[ix],y[ix])
                opt.zero_grad(set_to_none=True)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(net.actor.parameters(),1.)
                opt.step()
            if (OUT/"PAUSE").exists():return
        with torch.no_grad():m=loss(net.actor,*dev,stats=True)
        assert np.isfinite(list(m.values())).all()
        history.append(dict(epoch=epoch,demonstrations=BLOCK*BLOCKS,examples=count,lr=rate,**m))
        snap=dict(epoch=epoch,actor=net.actor.state_dict(),critic=net.critic.state_dict(),stats=history[-1],seed=SEED)
        if m["nll"]<best:
            best=m["nll"]
            save(BC/"best.pt",snap)
        save(BC/f"epoch_{epoch}.pt",snap)
        atomic(BC/"metrics.csv",history,write_rows)
        save(latest,dict(**snap,optimizer=opt.state_dict(),history=history,best=best))
        print(epoch,count,round(time.monotonic()-tick,1),*[round(v,4) for v in m.values()],flush=True)
    picked=torch.load(BC/"best.pt",map_location="cpu",weights_only=True)
    save(BC/"final.pt",picked)
    save_json(BC/"complete.json",dict(epochs=EPOCHS,selected=picked['epoch'],examples=history[-1]['examples'],
        steps=BLOCK*BLOCKS,sha=sha(BC/"final.pt")))
    print("BC complete",picked['epoch'],flush=True)


if __name__=="__main__":run()

