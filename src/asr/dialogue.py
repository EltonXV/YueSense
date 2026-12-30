"""Reproducible train-only turn pairing and separate noise stress fixtures."""
import json
from pathlib import Path
import random

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

from ..dataset import read_rows, select_split
from .train import read_audio

ROOT = Path("data")


def mix(parts, seed, snr):
    rng = np.random.default_rng(seed)
    x = np.concatenate([parts[0], np.zeros(rng.integers(1600, 11201)), parts[1]])
    x = x.astype(np.float64)
    delay = int(rng.integers(400, 1600))
    x[delay:] += rng.uniform(.08, .28) * x[:-delay].copy()
    noise = lfilter([1], [1, -rng.uniform(.4, .96)], rng.standard_normal(len(x)))
    x += noise * np.std(x) / np.std(noise) * 10**(-snr/20)
    return np.rint(x * min(1., 32000/max(1., abs(x).max()))).astype("<i2")


def pairs(rows, count, split, seed):
    rng = random.Random(seed)
    short = [r for r in rows if r['id'].startswith("cv21-") and r["duration"] <= 9]
    rng.shuffle(short)
    for i in range(count):
        a = short[2*i]
        b = next(r for r in short[2*i+1:] if r["speaker"] != a["speaker"] and r["text"] != a["text"])
        key = f"turn-{split}-{i:04}"
        snr = rng.uniform(10, 24) if split == "train" else 12
        audio = mix([np.frombuffer(read_audio(ROOT, r), dtype="<i2") for r in (a,b)], seed+i, snr)
        path = ROOT/"turns"/(key+".wav")
        wavfile.write(path, 16000, audio)
        text = a["text"] + " " + b["text"]
        yield dict(id=key, split=split, audio=path.relative_to(ROOT).as_posix(),
                   duration=len(audio)/16000, text=text, text_raw=text,
                   speaker=a["speaker"], session=key, speakers=[a["speaker"], b["speaker"]],
                   parents=[a["id"], b["id"]], snr_db=snr, source="CV21 synthetic pair")


def prepare():
    rows = read_rows(ROOT/"subtitle-replay.jsonl", "manifest")
    train = list(select_split(rows, "train").values())
    dev = list(select_split(rows, "dev").values())
    (ROOT/"turns").mkdir(exist_ok=True)
    rng = random.Random(91)
    replay = rng.sample([r for r in train if r["id"].startswith("cv21-")],512)
    replay += rng.sample([r for r in train if r["id"].startswith("fleurs-")],256)
    augmented = list(pairs(train,512,"train",91))
    stress = list(pairs(dev,80,"dev",2401))
    for group in [replay, augmented, dev, stress]:
        print(len(group), sum(r["duration"] for r in group)/3600)
    with (ROOT/"dialogue.jsonl").open("x", encoding="utf8") as f:
        for row in replay+augmented+dev+stress:
            print(json.dumps(row,ensure_ascii=False),file=f)


if __name__ == "__main__":
    prepare()
