"""Unseal CV21 yue test only for frozen-model evaluation."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import tarfile
import io
import math
import unicodedata

from .common_voice import read_labels, verify
from .experiment import atomic_text, save_json
from .metrics import normalize
from ..dataset import read_rows


def prepare_test(root):
    import numpy as np
    import soundfile as sf
    from scipy.io.wavfile import write
    from scipy.signal import resample_poly

    raw = root / "raw"
    source = json.loads((raw/"source.json").read_text())
    for item in source["files"]:
        verify(raw/Path(item["rfilename"]).name, item)
    labels = {s: read_labels(raw, s) for s in ("train","dev","test")}
    speakers = {}
    for split, files in labels.items():
        for row in files.values():
            key = row["client_id"]
            if not key or speakers.setdefault(key, split) != split:
                raise ValueError("Missing or overlapping speaker")
    anonymous = {v: f"speaker-{i:04}" for i,v in enumerate(sorted(speakers))}
    train = [r for r in read_rows(root/"fit.jsonl","manifest").values() if r["split"]=="train"]
    seen = {normalize(r["text"]) for r in train}
    audio_seen = set()
    for r in train:
        with (root/r["audio"]).open("rb") as f:
            audio_seen.add(hashlib.file_digest(f,"sha256").digest())
    target = root/"test"
    target.mkdir(exist_ok=True)
    rows = {}
    checks = Counter()
    with tarfile.open(raw/"yue_test_0.tar") as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.endswith(".mp3"):
                continue
            name = Path(entry.name).name
            label = labels["test"][name]
            text = unicodedata.normalize("NFC",label["sentence"]).strip()
            data, sr = sf.read(io.BytesIO(tar.extractfile(entry).read()), dtype="float32", always_2d=True)
            g = math.gcd(sr,16000)
            x = resample_poly(data.mean(axis=1),16000//g,sr//g)
            pcm = (np.clip(x,-1,1)*32767).round().astype("<i2")
            uid = "cv21-"+Path(name).stem.split("_")[-1]
            if uid in rows or not uid[5:].isdigit() or not len(pcm):
                raise ValueError(name)
            path = target/(uid+".wav")
            write(path,16000,pcm)
            with path.open("rb") as f:
                digest = hashlib.file_digest(f,"sha256").digest()
            checks["train_audio_overlap"] += int(digest in audio_seen)
            checks["train_text_overlap"] += int(normalize(text) in seen)
            checks["silent"] += int(not pcm.any())
            rows[uid] = dict(id=uid, split="test", session=uid, audio="test/"+path.name,
                             duration=len(pcm)/16000, text=text, text_raw=label["sentence"],
                             speaker=anonymous[label["client_id"]], sha256=digest.hex())
            if len(rows)%1000 == 0:
                print(len(rows),flush=True)
    if len(rows)!=len(labels["test"]) or len(rows)!=5129:
        raise ValueError("Incomplete test split")
    manifest = root/"test.jsonl"
    atomic_text(manifest, "".join(json.dumps(rows[k], ensure_ascii=False)+"\n" for k in sorted(rows)))
    stats = dict(checks, clips=len(rows), seconds=sum(r["duration"] for r in rows.values()),
                 speakers=len({r["speaker"] for r in rows.values()}),
                 characters=sum(len(normalize(r["text"])) for r in rows.values()),
                 test_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    save_json(root/"test-info.json",stats)
    print(stats)


if __name__=="__main__":
    prepare_test(Path("data/cv21"))
