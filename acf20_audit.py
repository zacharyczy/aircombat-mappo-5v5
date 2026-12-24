"""Spot-check archived evaluation episodes in the unoptimized environment."""
import time,sys,json
from air_cf import ROOT,Sampler,restore,sha,torch
from il_audit import Raw,load
from il_evaluate import records,play
P=ROOT/'runs/air_cf20m'
torch.set_num_threads(1)
for s in sys.argv[1:]:
    for tag in ['base','learn','short']:
        d=P/f's{s}'/tag
        for t in [10000000,20000000]:
            model=d/'checkpoints'/f'{t}.pt'
            if not model.exists():continue
            key=sha(model)
            net=Sampler(29,101)
            restore(net,load(model))
            net.actor.eval()
            for mode in ('greedy','sample'):
                test=d/'test'/f'{t}_{mode}.csv'
                if not test.exists():continue
                out=test.with_suffix('.replay.json')
                if out.exists():continue
                rows=records(test)
                assert len(rows)==1000
                checked=[]
                for i in (0,431,999):
                    r=play(Raw(),net,key,tag,t,13000000+i,mode,'test')
                    assert all(str(v)==rows[i][k] for k,v in r.items()),(r,rows[i])
                    checked.append(r)
                out.write_text(json.dumps(checked,indent=2),encoding='utf8')
                print(time.ctime(),s,tag,t,mode,'pass',flush=True)
