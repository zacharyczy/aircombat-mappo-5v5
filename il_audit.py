"""Check final training records, held-out selection, paired evaluation and replay."""
from il_finetune import *
from il_evaluate import policy,SPLITS,MODES,summary,verify,play,records
from il_report import read
from reward_env import RewardCombat
from collections import Counter

def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def same(a,b):
    for k in ('actor','critic'):
        assert set(a[k])==set(b[k])
        for name,v in a[k].items():
            assert torch.isfinite(v).all() and torch.equal(v,b[k][name])
class Raw(RewardCombat):
    def step(self,a):
        x,s,_,done=super().step(a)
        return x,s,POINTS[self.result],done

def audit_training(tag,bc):
    p=OUT/tag
    cfg=read(p/'config.json')
    end=read(p/'complete.json')
    assert set(cfg['source']) == set(FILES)
    for k, expected in cfg['source'].items():
        if sha(ROOT/k) == expected:
            continue
        # The pinned submodule may have been checked out with LF or CRLF.
        data = (ROOT/k).read_bytes().replace(b'\r\n', b'\n')
        assert k.startswith('upstream/') and expected in {
            hashlib.sha256(v).hexdigest() for v in (data, data.replace(b'\n', b'\r\n'))
        }, k
    assert cfg['reward']=={k:v for k,v in POINTS.items() if k} and cfg['gamma']==cfg['lam']==1
    assert cfg['rollout']==RUNS[tag] and cfg['bc']==sha(BC/'final.pt')
    latest=load(p/'resume.pt')
    step=latest['steps']
    assert cfg==latest['config'] and step==end['step']
    same(latest,load(p/'final.pt'))
    same(latest,load(p/'checkpoints'/f'{step}.pt'))
    same(bc,load(p/'checkpoints/0.pt'))
    nums=[0]*LANES
    totals=[0]*LANES
    c=Counter()
    logged=records(p/'updates.csv')
    assert len(logged)==len(latest['history'])==end['updates']
    prev=0
    for update,row in zip(latest['history'],logged):
        assert all(np.isfinite(v) and float(row[k])==v for k,v in update.items())
        u=update['step']
        assert u==min(prev+RUNS[tag],step)
        local=Counter()
        for e in records(p/'episodes'/f'{u}.csv'):
            i=int(e['lane'])
            assert int(e['scene'])==5000000+i+nums[i]*LANES
            nums[i]+=1
            totals[i]+=int(e['length'])
            assert prev<int(e['step'])<=u and int(e['step'])==(totals[i]-1)*LANES+i+1
            assert float(e['reward'])==POINTS[e['result']]
            local[e['result']]+=1
        assert all(update[k]==local[k] for k in POINTS if k)
        c.update(local)
        prev=u
    assert prev==step
    for i,ctx in enumerate(latest['contexts']):
        assert ctx['finished']==nums[i] and totals[i]+len(ctx['actions'])==step//LANES
        assert ctx['seed']==5000000+i+nums[i]*LANES
        env=Raw()
        o,s=env.reset(ctx['seed'])
        for a in ctx['actions']:
            o,s,r,d=env.step(np.asarray(a))
            assert not d and r==0
        assert fingerprint(s)==ctx['digest']
    return dict(steps=step,finished=sum(nums),episodes=dict(c),unfinished_steps=step-sum(totals))

def run():
    torch.set_num_threads(1)
    bc=load(BC/'final.pt')
    b=read(BC/'complete.json')
    assert b['sha']==sha(BC/'final.pt')
    scores=records(BC/'metrics.csv')
    assert len(scores)==b['epochs'] and int(min(scores,key=lambda r:float(r['nll']))['epoch'])==bc['epoch']==b['selected']
    demo=[read(OUT/'demo'/f'{i:03}.json') for i in range(120)]
    assert sum(q['samples'] for q in demo)==b['examples'] and sum(q['steps'] for q in demo)==b['steps']
    assert max(a[0] for q in demo for a in q['episodes'])<4000000
    info={t:audit_training(t,bc) for t in RUNS}
    starts={}
    checked=replayed=0
    for tag in ['teacher','bc',*RUNS]:
        p=OUT/tag
        if tag in RUNS:
            sel=read(p/'selection.json')
            points=sorted(int(f.stem) for f in (p/'checkpoints').glob('*.pt') if int(f.stem))
            assert points==sorted(set([h['step'] for h in load(p/'resume.pt')['history'] if marker(h['step'])]+[info[tag]['steps']]))
            def score(k):return sum(r['win'] for r in read(p/'validation'/f'{k}.json').values())
            assert max(points,key=score)==sel['best'] and points[-1]==sel['last'] and sel['score']==score(sel['best'])/4
            tests=sorted({sel['best'],sel['last']})
        else:points=tests=[0]
        for split,(start,n) in SPLITS.items():
            pts=points if split=='validation' else tests
            assert sorted(int(f.stem) for f in (p/split).glob('*.json'))==pts
            for step in pts:
                net,key=policy(tag,step)
                for m in (('script',) if tag=='teacher' else MODES):
                    rows=records(p/split/f'{step}_{m}.csv')
                    assert len(rows)==n
                    verify(rows,tag,step,split,m,key,start)
                    assert read(p/split/f'{step}.json')[m]==summary(rows)
                    initial=[r['initial'] for r in rows]
                    assert starts.setdefault(split,initial)==initial and len(set(initial))==n
                    checked+=len(rows)
                    if split=='test':
                        for i in [0,431,999]:
                            x=play(Raw(),net,key,tag,step,start+i,m,split)
                            assert all(str(v)==rows[i][k] for k,v in x.items()),(x,rows[i])
                            replayed+=1
    assert not set(starts['validation']).intersection(starts['test'])
    info.update(checked_eval_episodes=checked,raw_replays=replayed,bc=b,passed=True)
    save_json(OUT/'audit.json',info)
    print(info)

if __name__=='__main__':run()
