"""Prepare local Common Voice 21.0 yue train/dev TAR and TSV files for YueSense."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import tarfile
import unicodedata
from collections import Counter

from .metrics import normalize
from .experiment import atomic_text, save_json

REPO = "ming030890/common_voice_21_0_yue"
REVISION = "e09415a10a5aced0be938c15e9d2249b6b3cd696"


def verify(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Incorrect size: {path}")
    if "lfs" in item:
        digest = hashlib.sha256()
        expected = item["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
        expected = item["blobId"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def fetch(raw):
    import requests

    raw.mkdir(parents=True, exist_ok=True)
    meta = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}",
                        params={"blobs": "true"}, timeout=45)
    meta.raise_for_status()
    filenames = {f"audio/yue/{s}/yue_{s}_0.tar" for s in ("train", "dev", "test")}
    filenames.update(f"transcript/yue/{s}.tsv" for s in ("train", "dev", "test", "clip_durations"))
    files = [f for f in meta.json()["siblings"] if f["rfilename"] in filenames]
    if len(files) != 7 or sum(f["size"] for f in files) > 500_000_000:
        raise ValueError("Unexpected CV21 package list or size")
    for item in files:
        name = item["rfilename"]
        target = raw / Path(name).name
        if target.exists():
            verify(target, item)
            continue
        temp = target.with_suffix(".part")
        with requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}",
                          stream=True, timeout=70) as response:
            response.raise_for_status()
            with temp.open("wb") as stream:
                for block in response.iter_content(262144):
                    stream.write(block)
        verify(temp, item)
        temp.replace(target)
    save_json(raw / "source.json", dict(repo=REPO, rev=REVISION, files=files))


def read_labels(raw, split):
    with (raw / f"{split}.tsv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    lookup = {r["path"]: r for r in rows}
    if not lookup or len(lookup) != len(rows):
        raise ValueError(f"Empty or duplicate {split} labels")
    return lookup


def prepare_cv(root, dev_size=512):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from scipy.io.wavfile import write

    raw = root / "raw"
    source = json.loads((raw / "source.json").read_text())
    labels = {s: read_labels(raw, s) for s in ("train", "dev", "test")}
    speakers = {}
    held_out = set()
    for split, files in labels.items():
        for item in files.values():
            speaker = item["client_id"]
            if not speaker or speakers.setdefault(speaker, split) != split:
                raise ValueError("Missing or cross-split speaker")
            if split != "train":
                held_out.add(normalize(item["sentence"]))
        with tarfile.open(raw / f"yue_{split}_0.tar") as archive:
            names = [Path(m.name).name for m in archive if m.isfile() and m.name.endswith(".mp3")]
            if Counter(names) != Counter(files.keys()):
                raise ValueError(f"Missing or duplicate clips in {split}")
    print("Archive indexes match all three TSVs", flush=True)
    ids = {s: f"speaker-{i:04}" for i, s in enumerate(sorted(speakers))}
    prepared = {"train": [], "dev": []}
    stats = {}
    digests = set()
    for split in ("dev", "train"):
        target = root / split
        target.mkdir(exist_ok=True)
        rejected = Counter()
        rows = prepared[split]
        with tarfile.open(raw / f"yue_{split}_0.tar") as archive:
            for entry in archive:
                if not entry.isfile() or not entry.name.endswith(".mp3"):
                    continue
                name = Path(entry.name).name
                item = labels[split][name]
                text = unicodedata.normalize("NFC", item["sentence"]).strip()
                if not normalize(text) or (split == "train" and normalize(text) in held_out):
                    rejected["empty_or_heldout_sentence"] += 1
                    continue
                signal, rate = sf.read(io.BytesIO(archive.extractfile(entry).read()),
                                       dtype="float32", always_2d=True)
                factor = math.gcd(rate, 16000)
                signal = resample_poly(signal.mean(axis=1), 16000//factor, rate//factor)
                pcm = (np.clip(signal, -1, 1)*32767).round().astype("<i2")
                key = hashlib.sha256(pcm).digest()
                if not np.any(pcm) or len(pcm) > 480000 or key in digests:
                    rejected["duplicate_silent_or_long"] += 1
                    continue
                digests.add(key)
                uid = "cv21-" + Path(name).stem.split("_")[-1]
                if not uid[5:].isdigit():
                    raise ValueError(name)
                relative = f"{split}/{uid}.wav"
                write(root / relative, 16000, pcm)
                rows.append(dict(id=uid, audio=relative, split=split, duration=len(pcm)/16000,
                                 speaker=ids[item["client_id"]], session=uid, text_raw=item["sentence"],
                                 text=text, source=source["repo"], revision=source["rev"]))
        stats[split] = dict(original=len(labels[split]), kept=len(rows), rejected=dict(rejected),
                            hours=sum(r["duration"] for r in rows)/3600,
                            speakers=len({r["speaker"] for r in rows}))
        print(split, stats[split], flush=True)
    stats["test"] = {"sealed": len(labels["test"])}
    dev = sorted(prepared["dev"], key=lambda r: r["id"])
    sample = random.Random(42).sample(dev, min(dev_size, len(dev)))
    stats["validation_sample"] = dict(count=len(sample), speakers=len({r["speaker"] for r in sample}))
    for name, validation in [("manifest", dev), ("fit", sample)]:
        atomic_text(root / f"{name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n"
                                                  for r in prepared["train"] + validation))
    save_json(root / "stats.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download or verify the seven source files")
    parser.add_argument("--verify-only", action="store_true", help="Verify cached files without converting audio")
    args = parser.parse_args()
    root = Path("data/cv21")
    if args.download:
        fetch(root / "raw")
    if args.verify_only:
        for file in json.loads((root / "raw/source.json").read_text())["files"]:
            verify(root / "raw" / Path(file["rfilename"]).name, file)
    else:
        prepare_cv(root)
