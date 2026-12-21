"""Package only baseline artifacts. Never copy logs, virtual environments or upstream files."""
import argparse
from pathlib import Path
import shutil
import torch
from evaluate import ROOT, TARGETS, snapshot_step, sha


def copy(source, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if sha(source)!=sha(dest):
            raise FileExistsError(f"Different artifact already exists: {dest}")
        return
    shutil.copyfile(source,dest)


def collect(seed, first, second, out):
    for folder, budget in ((first,100000),(second,500000)):
        if not folder:
            continue
        resume=torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
        cfg=resume["config"]
        assert (cfg["seed"],cfg["steps"],cfg["n"],cfg["level"])==(seed,budget,5,3)
        assert all(sha(ROOT/k)==h for k,h in cfg["source_sha256"].items())
        if budget==100000:
            copy(folder/"resume.pt",out/"resume_100000.pt")
            copy(folder/"final.pt",out/"checkpoints"/"100000.pt")
            copy(folder/"checkpoints"/"50176.pt",out/"checkpoints"/"50176.pt")
            continue
        assert cfg["resumed_from_step"]==100000
        original=torch.load(first/"resume.pt",map_location="cpu",weights_only=True)
        for k in ("history","episodes"):
            assert original[k]==resume[k][:len(original[k])]
        for fname in ("config.json","final.pt","resume.pt","summary.json","updates.csv","episodes.csv"):
            copy(folder/fname,out/fname)
        for target in TARGETS:
            if 100000<target<500000:
                f=f"checkpoints/{snapshot_step(target)}.pt"
                copy(folder/f,out/f)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--first",type=Path,required=True,help="initial 100k experiment")
    parser.add_argument("--second",type=Path,help="continuation to a total of 500k")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    collect(args.seed,args.first,args.second,args.out)
    print("Collected",args.seed,args.out)
