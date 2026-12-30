"""Local non-commercial V5 mixture. Run from the project root with -m src.asr.v5_mix."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import random

import numpy as np
from scipy.io import wavfile

from ..dataset import read_rows
from .dialogue import ROOT, mix
from .train import read_audio
from .experiment import save_json

SEED = 505


def load(name):
    return read_rows(ROOT / name, "manifest")


def generate():
    rng = random.Random(SEED)
    base = load("dialogue.jsonl")
    gz = load("gz-v4.jsonl")
    replay = load("subtitle-replay.jsonl")
    held = load("gz_daily_local/holdout.jsonl")
    parents = {**replay, **gz}
    singles = [r for r in gz.values() if r["split"] == "train"]
    dev = [r for r in gz.values() if r["split"] == "dev" and r["id"].startswith("gz-")]
    if len(singles) != 3223 or len(dev) != 417 or len(held) != 417:
        raise ValueError("Unexpected Guangzhou split")
    reserved = {hashlib.sha256(read_audio(ROOT, r)).digest() for r in held.values()}
    protected = {r["speaker"] for r in held.values()}
    for r in parents.values():
        if r["id"] in held or r["speaker"] in protected or hashlib.sha256(read_audio(ROOT,r)).digest() in reserved:
            raise ValueError("Holdout collision")
    used = {k for r in base.values() for k in [r["id"], *r.get("parents", [])]}
    cv = [r for r in replay.values() if r["split"] == "train" and
          r["id"].startswith("cv21-") and r["duration"] <= 9]
    rng.shuffle(cv)
    cv.sort(key=lambda r: r["id"] in used)
    rng.shuffle(singles)
    folder = ROOT / "v5-turns"
    folder.mkdir(exist_ok=True)
    made = []
    for i in range(1536):
        a = singles.pop()
        pool = cv if i < 1024 else singles
        j = next(j for j,b in enumerate(pool) if b["speaker"] != a["speaker"]
                 and b["text"] != a["text"] and a["duration"] + b["duration"] < 24)
        b = pool.pop(j)
        if rng.random() < .5:
            a,b = b,a
        key = f"mix5-{i:04d}"
        snr = rng.uniform(10,24)
        pcm = mix([np.frombuffer(read_audio(ROOT,r),dtype="<i2") for r in (a,b)], SEED*100+i, snr)
        path = folder / (key+".wav")
        if path.exists():
            rate,existing = wavfile.read(path)
            if rate != 16000 or not np.array_equal(existing,pcm):
                raise ValueError("Existing audio differs: " + key)
        else:
            wavfile.write(path,16000,pcm)
        made.append(dict(id=key,split="train",audio=path.relative_to(ROOT).as_posix(),
                         duration=len(pcm)/16000,speaker=a["speaker"],session=key,
                         speakers=[a["speaker"],b["speaker"]],parents=[a["id"],b["id"]],
                         text=a["text"]+" "+b["text"],text_raw=a["text_raw"]+" "+b["text_raw"],
                         snr_db=snr,source="GZ+CV21" if i<1024 else "GZ+GZ",
                         license="CC-BY-NC-ND-4.0 (GZ), local noncommercial only"))
    rows = list(base.values()) + singles + made + dev
    speakers = {}
    counts = Counter()
    hours = Counter()
    for r in rows:
        for k in r.get("parents",[]):
            if parents[k]["split"] != r["split"]:
                raise ValueError("Parent split mismatch: " + k)
        for sp in r.get("speakers",[r["speaker"]]):
            if speakers.setdefault(sp,r["split"]) != r["split"] or sp in protected:
                raise ValueError("Speaker overlap: " + sp)
        label = r["split"] + "/" + r["source"]
        counts[label] += 1
        hours[r["split"]] += r["duration"]/3600
    output = ROOT / "mix-v5.jsonl"
    with output.open("x",encoding="utf8") as stream:
        for r in rows:
            print(json.dumps(r,ensure_ascii=False),file=stream)
    load(output.name)
    info = dict(counts=counts,hours=hours,seed=SEED,held_excluded=len(held),
                scope="Local noncommercial only. Do not distribute.",
                parents=["dialogue.jsonl","gz-v4.jsonl","subtitle-replay.jsonl"])
    save_json(folder/"summary.json",info)
    print(info,flush=True)


if __name__ == "__main__":
    generate()
