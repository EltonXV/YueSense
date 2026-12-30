"""Offline Q8 regression on deterministic dev slices and uncut WSYue recordings."""
from pathlib import Path
import hashlib
import io
import json
import random
import subprocess
import tarfile
import tempfile
import wave

from ..dataset import read_rows, select_split
from ..desktop.service import transcribe
from ..subtitles import generate, render
from . import segments_from_json
from .experiment import save_json
from .metrics import evaluate
from .real_scenes import reference, score, aggregate
from .subtitle_bench import Candidate
from .wsyue_local import intervals, HASHES

OUT = Path("runs/v51-regression")
VERSIONS = ("v1","v3","v4","v5","v51")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def samples():
    rows = list(select_split(read_rows("data/mix-v5.jsonl","manifest"),"dev").values())
    def pick(prefix, test, n):
        valid = sorted([r for r in rows if r["id"].startswith(prefix) and test(r["duration"])],
                       key=lambda r:r["id"])
        return random.Random(505).sample(valid,n)
    return {"long":pick("fleurs-",lambda d:d>=10,24),
            "short":pick("cv21-",lambda d:d<=3,12)+pick("gz-",lambda d:d<=3,12),
            "noise":pick("turn-",lambda d:True,24)}


def utterances(runtime, weights, folder):
    results = {}
    for group, rows in samples().items():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            args = [str(runtime.exe), "-m", str(weights), "-ng", "-t", "6", "-l", "zh",
                    "-oj", "-nt", "-bs", "1", "-bo", "1", "-nf"]
            prefixes = [Path(tmp)/str(i) for i in range(len(rows))]
            for row, prefix in zip(rows,prefixes):
                args += ["-f",str(Path("data")/row["audio"]),"-of",str(prefix)]
            with (folder/(group+".log")).open("wb") as log:
                subprocess.run(args,stdout=subprocess.DEVNULL,stderr=log,check=True)
            pred = {}
            for row,prefix in zip(rows,prefixes):
                payload=json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8-sig",errors="replace"), strict=False)
                pred[row["id"]] = dict(id=row["id"],model_version=folder.name,
                    asr_text=" ".join(segments_from_json(payload,timestamps=False)))
            save_json(folder/(group+".json"),pred)
            results[group] = evaluate({r["id"]:r for r in rows},pred)
            print(folder.name,group,results[group]["cer"],flush=True)
    save_json(folder/"utterances.json",results)


def recordings():
    root = Path("data/real-scenes/wsyue")
    # Full original takes, no reassembly or selection by observed ASR performance.
    ids = ("gd0027690_597240_627240","gd0007745_280410_310410",
           "xq0014537_349850_379850","xg0003311_534160_564160","xq0022652_0_30000")
    files = {}
    for kind, sha in HASHES.items():
        archive = root/(kind+".tar.gz")
        if digest(archive)!=sha:
            raise ValueError("Archive mismatch")
        with tarfile.open(archive) as tf:
            for m in tf:
                key=Path(m.name).stem
                if m.isfile() and key in ids and m.size<2000000:
                    files[key,kind]=tf.extractfile(m).read()
    for key in ids:
        audio=files[key,"wav"]
        with wave.open(io.BytesIO(audio)) as f:
            assert f.getparams()[:3]==(1,2,16000)
            duration=round(f.getnframes()/16)
        yield key,audio,duration,intervals(files[key,"TextGrid"].decode("utf8"),duration)


def uncut(runtime, key, folder):
    from opencc import OpenCC
    convert = OpenCC("t2s").convert
    results = {}
    for uid,pcm,duration,refs in recordings():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            audio=Path(tmp)/"uncut.wav"
            audio.write_bytes(pcm)
            result=transcribe(runtime,key,6,audio,lambda *_:None,lambda:False,mode="balanced",use_neural=True)
            cues=generate(result["original_segments"],duration,result["cantonese"],result["speech_ms"],
                          result["quiet_ms"]) if result else []
            if cues:
                text=render(cues,"srt",duration)
                (folder/(uid+".srt")).write_text(text,encoding="utf8")
                cues=reference(text,duration)
            results[uid]=dict(score(refs,cues,convert),duration=duration,
                              segments=len(result["original_segments"]) if result else 0)
    save_json(folder/"uncut.json",results)
    print(folder.name,"uncut",aggregate(results.values()),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("versions",choices=VERSIONS,nargs="+")
    parser.add_argument("--utterances-only", action="store_true")
    args=parser.parse_args()
    runtime=Candidate(Path("."))
    if not Path("models/scene-tools/ctc.onnx").is_file():
        raise FileNotFoundError("Missing desktop alignment assets")
    for v in args.versions:
        folder=OUT/v
        folder.mkdir(parents=True,exist_ok=True)
        key="yuesense-subtitle-"+v
        weights=runtime.model(key)
        config=dict(model=digest(weights),exe=digest(runtime.exe),manifest=digest(Path("data/mix-v5.jsonl")),
                    threads=6,mode="balanced",seed=505)
        signature=folder/"config.json"
        if signature.exists() and json.loads(signature.read_text())!=config:
            raise ValueError("Run signature changed")
        save_json(signature,config)
        if not (folder/"utterances.json").exists():
            utterances(runtime,weights,folder)
        if not args.utterances_only and not (folder/"uncut.json").exists():
            uncut(runtime,key,folder)
