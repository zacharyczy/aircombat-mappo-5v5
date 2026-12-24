"""Wait for frozen snapshots without delaying training. One worker per mode."""
import time,sys,json
from acf20_train import c,ROOT,CUT,point
from il_evaluate import verify,records,play,summary,SPLITS
from acf20_fast import enable
TEST=(2000000,10000000,20000000)
VALID=(0,500000,*range(2000000,20000001,2000000))
TAGS=('base','short','learn')
def tasks(mode):
    for split,points in [('test',TEST[::-1]),('validation',VALID)]:
        for t in points:
            for root in sorted(ROOT.glob('s[0-9][0-9]')):
                for tag in TAGS:
                    p=root/tag
                    model=p/'checkpoints'/f'{point(t)}.pt'
                    result=p/split/f'{point(t)}_{mode}.json'
                    if model.is_file() and not result.exists():
                        yield root,tag,point(t),mode,split
def evaluate(env,root,tag,t,mode,split):
    dest=root/tag/split
    dest.mkdir(exist_ok=True)
    keyfile=root/tag/'checkpoints'/f'{t}.pt'
    ck=c.torch.load(keyfile,weights_only=True,map_location='cpu')
    assert ck['steps']==t and ck['config']['tag']==tag and ck['config']['seed']==int(root.name[1:])
    key=c.sha(keyfile)
    net=c.Sampler(29,101)
    c.restore(net,ck)
    net.actor.eval()
    start,n=SPLITS[split]
    file=dest/f'{t}_{mode}.csv'
    old=c.ROOT/'runs/air_cf2m'/tag/split/file.name
    if root.name=='s42' and old.exists():
        rows=records(old)
    else:
        block=dest/'blocks'
        block.mkdir(exist_ok=True)
        rows=[]
        for i in range(start,start+n,50):
            part=block/f'{t}_{mode}_{i}.csv'
            if not part.exists():
                if (ROOT/'STOP_EVAL').exists() or time.time()>=CUT: return False
                q=[play(env,net,key,tag,t,j,mode,split) for j in range(i,i+50)]
                verify(q,tag,t,split,mode,key,i)
                c.atomic(part,q,c.write_rows)
            rows.extend(records(part))
    assert len(rows)==n
    verify(rows,tag,t,split,mode,key,start)
    c.atomic(file,rows,c.write_rows)
    stats=summary(rows)
    c.atomic(file.with_suffix('.json'),stats,c.save_json)
    print(time.ctime(),root.name,tag,t,mode,split,stats['win_pct'],stats['timeout_pct'],flush=True)
    return True
def main(mode):
    c.torch.set_num_threads(1)
    enable()
    env=c.Terminal()
    while time.time()<CUT and not (ROOT/'STOP_EVAL').exists():
        task=next(tasks(mode),None)
        if task:
            if not evaluate(env,*task):break
        elif (ROOT/'TRAINING_DONE').exists():break
        else:time.sleep(20)
if __name__=='__main__':main(sys.argv[1])
