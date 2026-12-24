"""Evaluate a frozen MAPPO policy on fresh 5v5 openings without modifying archived results."""
import argparse,json,torch
from il_evaluate import play,policy,summary,Terminal,OUT

from il_workspace import checked, manifest
from il_finetune import restore, Sampler, sha


def published(tag, step):
    if tag == 'teacher':
        return None, 'L3-fight'
    path = checked('models/bc.pt' if tag == 'bc' else f'models/{tag}_{step}.pt')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if tag != 'bc':
        assert ck['steps'] == step and ck['config']['tag'] == tag
        assert ck['config']['bc'] == manifest()['bc']['sha']
    net = Sampler(29, 101)
    restore(net, ck)
    net.actor.eval()
    return net, sha(path)


def run():
    p=argparse.ArgumentParser()
    p.add_argument('--published', action='store_true', help='Use the versioned results_bc5 models')
    p.add_argument('--tag',choices=['bc','teacher','J0','J1'],default='J0')
    p.add_argument('--step',type=int,help='Defaults to the validation-selected checkpoint')
    p.add_argument('--mode',choices=['greedy','sample'],default='greedy')
    p.add_argument('--start',type=int,default=23000000)
    p.add_argument('--n',type=int,default=10)
    a=p.parse_args()
    if a.n<1:p.error('n must be positive')
    if a.tag=='teacher':a.mode='script'
    t=0 if a.tag in ('teacher','bc') else (a.step if a.step is not None else
            manifest()['selection'][a.tag]['best'] if a.published else
            json.loads((OUT/a.tag/'selection.json').read_text())['best'])
    torch.set_num_threads(1)
    env=Terminal()
    net,key=(published if a.published else policy)(a.tag,t)
    rows=[play(env,net,key,a.tag,t,i,a.mode,'demo') for i in range(a.start,a.start+a.n)]
    print(a.tag,t,a.mode,a.start,summary(rows))
if __name__=='__main__':run()
