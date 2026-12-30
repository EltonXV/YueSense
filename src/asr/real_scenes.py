"""Offline paired Q8 replay. Only explicitly reviewed local references are accepted."""
import argparse
from collections import Counter
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import tempfile
import wave

from .experiment import save_json
from .metrics import distance, normalize
from .subtitle_bench import Candidate
from ..desktop.service import convert, transcribe
from ..subtitles import Cue, generate, parse_time, render, validate

SCENES = ("film", "interview", "group")
ROOT = Path("data/real-scenes")


def reference(text, duration):
    cues = []
    for block in re.split(r"\n\s*\n",text.strip().replace("\r","")):
        _, times, value = block.split("\n",2)
        a,b = (parse_time(s) for s in times.split("-->"))
        value = unescape(re.sub(r"</?(?:i|b|u)>","",value)).strip()
        if not 0 <= a < b <= duration or not value or (cues and a < cues[-1].start):
            raise ValueError("Check reference timestamps and text")
        cues.append(Cue(a,b,value))
    if not normalize("".join(c.text for c in cues)):
        raise ValueError("Missing verbatim Cantonese reference")
    return cues


def union(cues):
    spans = []
    for c in cues:
        if spans and c.start <= spans[-1][1]:
            spans[-1] = (spans[-1][0],max(c.end,spans[-1][1]))
        else:
            spans.append((c.start,c.end))
    return spans


def matched(left,right,tolerance=300):
    i = j = hits = 0
    while i < len(left) and j < len(right):
        if abs(left[i]-right[j]) <= tolerance:
            hits += 1
            i += 1
            j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    return hits


def score(ref, hyp, convert_script=str):
    gold = normalize(convert_script("".join(c.text for c in ref)))
    pred = normalize(convert_script("".join(c.text for c in hyp)))
    a,b = union(ref),union(hyp)
    total = sum(y-x for x,y in a)
    shown = sum(y-x for x,y in b)
    i = j = overlap = 0
    while i < len(a) and j < len(b):
        overlap += max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    hits = sum(matched(sorted(getattr(c,k) for c in ref),sorted(getattr(c,k) for c in hyp))
               for k in ("start","end"))
    return dict(chars=len(gold), errors=distance(gold,pred), overlap=overlap,
                union=total+shown-overlap, extra_ms=shown-overlap, missed_ms=total-overlap,
                hits=hits, boundaries=2*(len(ref)+len(hyp)), cues=len(hyp),
                short=sum(c.end-c.start<800 for c in hyp))


def aggregate(records):
    t = Counter()
    for row in records:
        t.update(row)
    return dict(cer=t["errors"]/t["chars"],iou=t["overlap"]/t["union"],
                boundary_f1=2*t["hits"]/t["boundaries"],extra_ms=t["extra_ms"],
                missed_ms=t["missed_ms"],short_rate=t["short"]/max(1,t["cues"]))


def better(v1,v3):
    return (v3["cer"] < v1["cer"] and v3["iou"] > v1["iou"]
            and v3["boundary_f1"] > v1["boundary_f1"]
            and all(v3[k] <= v1[k] for k in ("extra_ms","missed_ms","short_rate")))


def summary(records):
    groups = {}
    stable = True
    for scene in (*SCENES,"all"):
        batch = [r for r in records if scene=="all" or r["scene"]==scene]
        sources = {r["source"] for r in batch}
        item = dict(clips=len(batch),sources=len(sources))
        if batch:
            for v in ("v1","v3"):
                item[v] = aggregate(r[v] for r in batch)
        if len(sources)<2 or not better(item["v1"],item["v3"]):
            stable = False
        for source in sources:
            by_source = [r for r in batch if r["source"]==source]
            if not better(*(aggregate(r[v] for r in by_source) for v in ("v1","v3"))):
                stable = False
        groups[scene] = item
    return dict(recommended="v3" if stable else "v1", groups=groups, mode="balanced", threads=6,
                precision="q8_0", coverage_complete=all(groups[s]["sources"]>=2 for s in SCENES))


def local_file(scene, name):
    if not isinstance(name,str) or not name or any(c in name for c in "/\\:") or name in (".",".."):
        raise ValueError("Expected local filename")
    path = ROOT/scene/name
    if not path.is_file() or path.resolve().parent != ROOT.resolve()/scene:
        raise ValueError("Missing local media or reference")
    return path


def evaluate(out, wsyue=False, holdout=False):
    script = str
    if wsyue or holdout:
        from opencc import OpenCC
        script = OpenCC("t2s").convert
    records = []
    seen = set()
    runtime = Candidate(Path.cwd())
    out.mkdir(parents=True,exist_ok=False)
    manifest = ROOT/("holdout.jsonl" if holdout else "wsyue.jsonl" if wsyue else "pairs.jsonl")
    for number,line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(),1):
        if not line.strip():
            continue
        row = json.loads(line)
        scene = row["scene"]
        if (scene not in SCENES or row.get("reviewed") is not True or
                not re.fullmatch(r"[\w-]{1,64}",row["source"])):
            raise ValueError(f"Invalid review on line {number}")
        media = local_file(scene,row["media"])
        labels = local_file(scene,row["srt"])
        with tempfile.TemporaryDirectory(dir=out) as folder:
            path = Path(folder)/"clip.wav"
            clip = convert(media,path,lambda *_:None,lambda:False)
            duration = round(clip.duration*1000)
            ref = reference(labels.read_text(encoding="utf-8-sig"),duration)
            digest = sha256()
            with wave.open(str(path)) as f:
                while pcm := f.readframes(16000):
                    digest.update(pcm)
            if digest.digest() in seen:
                raise ValueError("Duplicate PCM across scene references")
            seen.add(digest.digest())
            record = dict(scene=scene,source=row["source"],pcm=digest.hexdigest(),
                          reference=sha256(labels.read_bytes()).hexdigest(),duration_ms=duration)
            for version in ("v1","v3"):
                key = "yuesense-subtitle-"+version
                result = transcribe(runtime,key,6,path,lambda *_:None,lambda:False,mode="balanced")
                hyp = generate(result["original_segments"],duration,result["cantonese"],
                               result["speech_ms"],result.get("quiet_ms",[])) if result else []
                validate(hyp,duration)
                if hyp:
                    text = render(hyp,"srt",duration)
                    (out/f"{number}-{version}.srt").write_text(text,encoding="utf8")
                    hyp = reference(text,duration)
                record[version] = score(ref,hyp,script)
                print(number,scene,version,record[version]["errors"],record[version]["chars"],flush=True)
            records.append(record)
            save_json(out/"details.json",records)
    report = summary(records)
    report["normalization"] = "OpenCC t2s + normalize" if wsyue or holdout else "normalize"
    save_json(out/"summary.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=lambda x: x if re.fullmatch(r"[\w-]+",x) else parser.error("Local run name required"))
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--wsyue",action="store_true")
    options.add_argument("--holdout",action="store_true")
    args = parser.parse_args()
    evaluate(Path("runs/real-scenes")/args.run,args.wsyue,args.holdout)
