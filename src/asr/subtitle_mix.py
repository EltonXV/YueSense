"""Prepare a fixed mixed pilot from FLEURS yue_hant_hk and CV21."""
import hashlib
import io
import json
from pathlib import Path
import random
import re
import tarfile

import numpy as np
from scipy.io import wavfile

from .fleurs import REVISION
from .metrics import normalize
from ..dataset import read_rows

ROOT = Path("data/fleurs-yue")
HASHES = {
    "train.tar.gz": "fc149199b47698cb0aa6ed6154f069560fb1a06cc0a2a220cfcfd3c8d7574f9c",
    "dev.tar.gz": "7d4cd3a51507fb6a6d214b4e8ad79d383a487d6f5c870f3142bfe37bf005f03d",
    "train.tsv": "75051fda6572b6348a1e9bdbce4461b01b7db8917ae2ee1cc508e2716ff690bf",
    "dev.tsv": "7c02bf511f3962598845c3e0a673dd52f5d59e0d5b7fe7850c4c13b8ffab1b2d",
}


def prepare(replay_heavy=False):
    for name, digest in HASHES.items():
        with (ROOT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(name)
    rng = random.Random(42)
    cv = read_rows("data/cv21/fit.jsonl", "manifest")
    excluded = set()
    for file in ("manifest", "test"):
        for row in read_rows(f"data/cv21/{file}.jsonl", "manifest").values():
            excluded.add(normalize(row["text"]))
    rows = []
    train_counts = (384, 1536) if replay_heavy else (640, 640)
    for split, n, replay in [("dev", 96, 192), ("train", *train_counts)]:
        candidates = [r for r in cv.values() if r["split"] == split]
        for row in rng.sample(candidates, replay):
            rows.append(dict(row, audio="cv21/" + row["audio"]))
        labels = {}
        for line in (ROOT / (split+".tsv")).read_text(encoding="utf8").splitlines():
            _, name, text, *_ = line.split("\t")
            labels[name] = text.strip()
        folder = ROOT / split
        folder.mkdir(exist_ok=True)
        count = 0
        with tarfile.open(ROOT / (split+".tar.gz"), "r|gz") as archive:
            for member in archive:
                name = Path(member.name).name
                if not member.isfile() or member.size > 2000000 or not re.fullmatch(r"\d+\.wav", name):
                    continue
                text = labels.get(name, "")
                key = normalize(text)
                if key in excluded or not 10 <= len(key) <= 62:
                    continue
                rate, x = wavfile.read(io.BytesIO(archive.extractfile(member).read()))
                duration = len(x)/rate
                if rate != 16000 or x.ndim != 1 or not 4 <= duration <= 18:
                    continue
                if x.dtype.kind == "f":
                    x = (np.clip(x, -1, 1)*32767).astype("<i2")
                if x.dtype != np.int16 or not x.any():
                    continue
                wavfile.write(folder/name, rate, x)
                uid = "fleurs-" + name[:-4]
                rows.append(dict(id=uid, audio=(folder/name).relative_to("data").as_posix(),
                                 split=split, speaker="unknown-fleurs-"+split, session=uid,
                                 text=text, text_raw=text, duration=duration, source="google/fleurs",
                                 revision=REVISION, license="CC-BY-4.0"))
                excluded.add(key)
                count += 1
                if count == n:
                    break
        if count != n:
            raise ValueError((split, count))
        excluded.update(map(normalize, labels.values()))
        for source in ("fleurs-", "cv21-"):
            part = [r for r in rows if r["split"] == split and r["id"].startswith(source)]
            print(split, source, len(part), sum(r["duration"] for r in part)/3600)
    dest = "data/subtitle-replay.jsonl" if replay_heavy else "data/subtitle-mix.jsonl"
    with Path(dest).open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-heavy", action="store_true")
    prepare(parser.parse_args().replay_heavy)
