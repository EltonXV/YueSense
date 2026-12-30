"""Choose an experiment on frozen dev only. A candidate never changes desktop defaults."""
import json
from pathlib import Path

from ..dataset import read_rows, select_split
from .experiment import save_json
from .metrics import evaluate

ROOT = Path("runs/v51-regression")
ARMS = ("control", "clean", "reduced")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def breakdown(dev, path):
    pred = read_rows(path, "predictions")
    if pred.keys()!=dev.keys():
        raise ValueError("Prediction set differs from frozen validation")
    groups = {}
    for name,prefix in (("all",""),("turn","turn-"),("gz","gz-"),("cv","cv21-"),("fleurs","fleurs-")):
        refs={k:r for k,r in dev.items() if k.startswith(prefix)}
        groups[name]=evaluate(refs,{k:pred[k] for k in refs})
    return groups


def select():
    ROOT.mkdir(exist_ok=True,parents=True)
    dev=select_split(read_rows("data/mix-v5.jsonl","manifest"),"dev")
    if len(dev)!=785:
        raise ValueError("Unexpected development split")
    runs={"v4":breakdown(dev,Path("runs/mix-v5-local/baseline.jsonl")),
          "v5":breakdown(dev,Path("runs/mix-v5-local/asr.jsonl"))}
    control=read(Path("runs/v51-control/config.json"))
    for arm in ARMS:
        folder=Path("runs/v51-"+arm)
        cfg=read(folder/"config.json")
        history=read(folder/"metrics.json")
        if history["status"]!="completed" or len(history["history"])!=250:
            raise ValueError("Incomplete experiment")
        if any(cfg[k]!=control[k] for k in ("seed","model_sha256","init_sha256","batch_size","accumulate",
                                           "schedule","epochs","train_count","lr","warmup_ratio")):
            raise ValueError("Different training conditions")
        if select_split(read_rows(cfg["manifest"],"manifest"),"dev")!=dev:
            raise ValueError("Different validation samples")
        runs[arm]=breakdown(dev,folder/"asr.jsonl")
        if history["history"][-1]["dev"]["cer"]!=runs[arm]["all"]["cer"]:
            raise ValueError("Metrics differ")
    winner=min(ARMS,key=lambda a:tuple(runs[a][k]["errors"] for k in ("all","turn","gz")))
    save_json(ROOT/"selection.json",dict(winner=winner,dev=runs,order=["all","turn","gz"]))
    print(winner)


if __name__=="__main__":
    select()
