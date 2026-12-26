"""Frozen test evaluation. One GGML engine, same decoding, ID-checked resumable batches."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

from ..dataset import read_rows
from . import segments_from_json
from .experiment import save_json, atomic_text
from .export import digest
from .metrics import evaluate, normalize

DATA = Path("data/cv21")
MODELS = Path("models/yuesense-cv21")
FILES = {"base": Path("build/cv21-eval/ggml-model.bin"),
         **{n: MODELS/(n+".bin") for n in ("f16", "q8_0", "q5_0")}}
OPTIONS = ["-t", "4", "-l", "zh", "-oj", "-nt", "-bs", "1", "-bo", "1", "-nf"]


def alignment(ref, hyp):
    """Compute (cost, matches, substitutions, deletions, insertions) with diagonal-first ties."""
    prev = [(j,0,0,0,j) for j in range(len(hyp)+1)]
    for i,x in enumerate(ref,1):
        current = [(i,0,0,i,0)]
        for j,y in enumerate(hyp,1):
            e,h,s,d,k = prev[j-1]
            if x == y:
                current.append((e,h+1,s,d,k))
                continue
            diagonal = (e+1,h,s+1,d,k)
            e,h,s,d,k = prev[j]
            delete = (e+1,h,s,d+1,k)
            e,h,s,d,k = current[-1]
            insert = (e+1,h,s,d,k+1)
            current.append(min(diagonal,delete,insert,key=lambda v:v[0]))
        prev = current
    return prev[-1]


def scores(ref, pred):
    result = evaluate(ref,pred)
    stats = [alignment(normalize(row["text"]), normalize(pred[key]["asr_text"])) for key,row in ref.items()]
    errors,h,s,d,i = map(sum, zip(*stats))
    if errors != result["errors"] or h+s+d != result["characters"]:
        raise ValueError("CER cross-check failed")
    exact = sum(x[0]==0 for x in stats)
    result.update(hits=h,substitutions=s,deletions=d,insertions=i,exact=exact,
                  accuracy=1-result["cer"], precision=h/(h+s+i) if h+s+i else 0,
                  recall=h/(h+s+d), f1=2*h/(2*h+2*s+d+i), sentence_accuracy=exact/len(stats),
                  empty=sum(not p["asr_text"].strip() for p in pred.values()))
    return result


def batch(engine, model, version, rows, log):
    import psutil
    with tempfile.TemporaryDirectory(dir="build") as folder:
        command = [str(engine), "-m", str(model), *OPTIONS]
        prefixes = [Path(folder)/str(i) for i in range(len(rows))]
        for r,p in zip(rows,prefixes):
            command += ["-f",str(DATA/r["audio"]),"-of",str(p)]
        peak = 0
        with log.open("wb") as f:
            start = time.perf_counter()
            with subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=f) as proc:
                info = psutil.Process(proc.pid)
                while proc.poll() is None:
                    try:
                        mem = info.memory_info()
                        peak = max(peak,getattr(mem,"peak_wset",mem.rss))
                        proc.wait(0.1)
                    except (subprocess.TimeoutExpired, psutil.NoSuchProcess):
                        pass
            elapsed = time.perf_counter()-start
        trace = log.read_text(encoding="utf-8",errors="replace")
        if proc.returncode or "using CUDA0 backend" not in trace or "CUDA error" in trace:
            raise RuntimeError(f"{log}: {proc.returncode} {trace[-600:]}")
        preds = []
        for row,p in zip(rows,prefixes):
            raw = p.with_suffix(".json").read_bytes()
            try:
                decoded = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                # Preserve malformed token bytes for inspection and score U+FFFD.
                log.with_name(row["id"] + ".raw").write_bytes(raw)
                decoded = raw.decode("utf-8-sig", errors="replace")
            payload = json.loads(decoded, strict=False)
            text = " ".join(segments_from_json(payload,timestamps=False))
            preds.append(dict(id=row["id"], asr_text=text, model_version=version))
        return dict(seconds=elapsed, peak_mib=peak/2**20, predictions=preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/cv21-test"))
    parser.add_argument("--engine", type=Path, default=Path("build/cv21-gpu11/whisper-cli.exe"))
    args = parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    manifest=DATA/"test.jsonl"
    ref = read_rows(manifest,"manifest")
    rows = list(ref.values())
    if len(ref)!=5129 or any(r["split"]!="test" for r in rows):
        raise ValueError("Expected the complete 5129 clip test set")
    total = sum(r["duration"] for r in rows)
    exported = json.loads((MODELS/"export.json").read_text())
    hashes = {name:digest(path) for name,path in FILES.items()}
    for name in ("f16","q8_0","q5_0"):
        if hashes[name]!=exported["artifacts"][name+".bin"]["sha256"]:
            raise ValueError(name)
    for r in rows:
        if digest(DATA/r["audio"])!=r["sha256"]:
            raise ValueError(r["id"])
    config = dict(engine=digest(args.engine), options=OPTIONS, models=hashes, manifest=digest(manifest),
                  chunk_size=256, seconds=total, speakers=len({r["speaker"] for r in rows}))
    if (out/"config.json").exists() and json.loads((out/"config.json").read_text())!=config:
        raise ValueError("Resume fingerprint mismatch")
    save_json(out/"config.json", config)
    summary = {}
    for version,path in FILES.items():
        chunks=out/version
        chunks.mkdir(exist_ok=True)
        elapsed=peak=0
        predictions=[]
        for start in range(0,len(rows),config["chunk_size"]):
            part=rows[start:start+config["chunk_size"]]
            dest=chunks/f"{start:05d}.json"
            if not dest.exists():
                result = batch(args.engine,path,version,part,dest.with_suffix(".log"))
                save_json(dest,result)
            result=json.loads(dest.read_text(encoding="utf-8"))
            if [p["id"] for p in result["predictions"]]!=[r["id"] for r in part]:
                raise ValueError(dest)
            predictions.extend(result["predictions"])
            elapsed+=result["seconds"]
            peak=max(peak,result["peak_mib"])
            print(f"{version} {len(predictions)}/{len(rows)} {elapsed:.1f}s",flush=True)
        file=out/(version+".jsonl")
        atomic_text(file,"".join(json.dumps(p,ensure_ascii=False)+"\n" for p in predictions))
        result=scores(ref,read_rows(file,"predictions"))
        result.update(seconds=elapsed,rtf=elapsed/total,peak_mib=peak,bytes=path.stat().st_size)
        summary[version]=result
        save_json(out/"results.json",summary)
        print(version,result,flush=True)


if __name__=="__main__":
    main()
