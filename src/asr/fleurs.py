"""Fetch a small, train-only engineering fixture from Google FLEURS (CC BY 4.0)."""
import io
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import requests
from scipy.io import wavfile

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
ROOT = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/yue_hant_hk/"


def prepare(folder, count=32):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.jsonl"
    if manifest.exists():
        raise FileExistsError(manifest)
    response = requests.get(ROOT + "train.tsv", timeout=45)
    response.raise_for_status()
    lines = (line.split("\t") for line in response.content.decode("utf-8").splitlines())
    labels = {fields[1]: fields[2].strip() for fields in lines}
    rows = {}
    with requests.get(ROOT + "audio/train.tar.gz", stream=True, timeout=60) as stream:
        stream.raise_for_status()
        with tarfile.open(fileobj=stream.raw, mode="r|gz") as archive:
            for member in archive:
                name = Path(member.name).name
                if not member.isfile() or member.size > 4000000 or not re.fullmatch(r"\d+\.wav", name):
                    continue
                if not labels.get(name) or name in rows:
                    continue
                rate, samples = wavfile.read(io.BytesIO(archive.extractfile(member).read()))
                if rate != 16000 or samples.ndim != 1 or not 2 <= len(samples)/rate <= 15:
                    continue
                if samples.dtype.kind == "f":
                    samples = (np.clip(samples, -1, 1) * 32767).astype("<i2")
                if samples.dtype != np.int16:
                    raise ValueError(samples.dtype)
                wavfile.write(folder / name, rate, samples)
                key = "fleurs-" + name[:-4]
                rows[name] = dict(id=key, audio=name, split="train", duration=len(samples)/rate,
                                  speaker="unknown-fleurs-train", session=key,
                                  text_raw=labels[name], text=labels[name],
                                  source="google/fleurs", revision=REVISION, license="CC-BY-4.0")
                if len(rows) == count:
                    break
    if len(rows) != count:
        raise ValueError(f"Only found {len(rows)} clips")
    with manifest.open("x", encoding="utf-8") as out:
        for row in rows.values():
            print(json.dumps(row, ensure_ascii=False), file=out)
    print(manifest, len(rows), sum(r["duration"] for r in rows.values()))


if __name__ == "__main__":
    prepare("data/fleurs-smoke")
