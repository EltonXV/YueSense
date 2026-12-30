"""Frozen Guangzhou utterance comparison, Q8 CPU without long-audio segmentation."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

from ..dataset import read_rows
from ..desktop.service import Runtime
from . import segments_from_json
from .evaluate_test import scores
from .experiment import save_json, atomic_text
from .export import digest
from .train import read_audio


def validate(data):
    held = read_rows(data/"gz_daily_local/holdout.jsonl", "manifest")
    if len(held) != 417 or any(r["split"] != "test" or r["speaker"] != "gz-G0054" for r in held.values()):
        raise ValueError("Expected the frozen G0054 test split")
    hashes = {hashlib.sha256(read_audio(data, r)).digest() for r in held.values()}
    if len(hashes) != len(held):
        raise ValueError("Duplicate holdout audio")
    for name in ("gz-v4.jsonl", "dialogue.jsonl", "cv21/fit.jsonl"):
        path = data/name
        for r in read_rows(path, "manifest").values():
            if r["split"] == "test":
                continue
            if (r["id"] in held or r["speaker"] == "gz-G0054" or
                    hashlib.sha256(read_audio(data / ("cv21" if "/" in name else ""), r)).digest() in hashes):
                raise ValueError("Overlap with " + name)
    return held


def main():
    data = Path("data")
    runtime = Runtime(Path("."))
    out = Path("runs/gz-v4-local/q8-test")
    held = validate(data)
    versions = ("v1", "v3", "v4")
    options = ["-ng", "-t", "6", "-l", "zh", "-oj", "-nt", "-bs", "1", "-bo", "1", "-nf"]
    signature = dict(options=options, engine=digest(runtime.exe),
                     manifest=digest(data/"gz_daily_local/holdout.jsonl"),
                     models={v: digest(runtime.model(v)) for v in versions})
    out.mkdir(exist_ok=True)
    spec = out/"config.json"
    if spec.exists() and json.loads(spec.read_text(encoding="utf8")) != signature:
        raise ValueError("Frozen evaluation configuration changed")
    save_json(spec, signature)
    results = {}
    rows = list(held.values())
    for v in versions:
        pred = {}
        for start in range(0, len(rows), 48):
            batch = rows[start:start+48]
            cache = out/f"{v}-{start}.json"
            if not cache.exists():
                with tempfile.TemporaryDirectory(dir=out) as folder:
                    args = [str(runtime.exe), "-m", str(runtime.model(v)), *options]
                    prefixes = [Path(folder)/str(i) for i in range(len(batch))]
                    for r, prefix in zip(batch, prefixes):
                        args.extend(["-f", str(data/r["audio"]), "-of", str(prefix)])
                    with (out/f"{v}.log").open("ab") as log:
                        subprocess.run(args, stdout=subprocess.DEVNULL, stderr=log, check=True)
                    decoded = {}
                    for r, prefix in zip(batch, prefixes):
                        raw = prefix.with_suffix(".json").read_text(encoding="utf-8-sig",errors="replace")
                        words = segments_from_json(json.loads(raw, strict=False), timestamps=False)
                        decoded[r["id"]] = dict(id=r["id"], asr_text=" ".join(words), model_version=v)
                    save_json(cache, decoded)
            chunk = json.loads(cache.read_text(encoding="utf8"))
            if list(chunk) != [r["id"] for r in batch] or any(
                    k != row["id"] or row["model_version"] != v for k,row in chunk.items()):
                raise ValueError("Batch mismatch")
            pred.update(chunk)
            print(v,len(pred),flush=True)
        atomic_text(out/f"{v}.jsonl","".join(json.dumps(p,ensure_ascii=False)+"\n" for p in pred.values()))
        results[v] = scores(held,pred)
        print(v,results[v],flush=True)
        save_json(out/"results.json",results)


if __name__ == "__main__":
    main()
