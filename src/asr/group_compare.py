"""Paired offline long-track and isolated evaluations. No reference fed to inference."""
import json
import hashlib
from pathlib import Path
import tempfile

from .experiment import save_json
from .real_scenes import ROOT, score, aggregate, reference, local_file
from .scene_stress import join
from .subtitle_bench import Candidate
from ..desktop.service import transcribe
from ..subtitles import generate,render

def read(name):
    return [json.loads(line) for line in (ROOT/(name+".jsonl")).read_text(encoding="utf8").splitlines()]


def evaluate(out, isolated=False, neural_only=False, versions=("v1","v3","v4")):
    from opencc import OpenCC
    script = OpenCC("t2s").convert
    out.mkdir(parents=True,exist_ok=False)
    batches = {"original":[r for r in read("wsyue")+read("holdout") if r["scene"]=="group"],
               "extra":read("extra"),"blind":read("blind")}
    seen = set()
    for rows in batches.values():
        for row in rows:
            digest = hashlib.sha256(local_file("group",row["media"]).read_bytes()).digest()
            if digest in seen:
                raise ValueError("Duplicate source")
            seen.add(digest)
    runtime = Candidate(Path.cwd())
    profiles = list(versions)
    if not (runtime.root/"models/scene-tools/ctc.onnx").is_file():
        raise FileNotFoundError("Neural alignment assets required")
    if not (isolated or neural_only):
        profiles += ["legacy-v1", "legacy-v3"]
    details = {}
    for batch,rows in batches.items():
        if isolated and batch=="original":
            continue
        for idx,part in enumerate(([r] for r in rows) if isolated else [rows]):
            with tempfile.TemporaryDirectory(dir=out) as folder:
                audio = Path(folder)/"audio.wav"
                refs,duration,gaps = join(part,audio)
                for profile in profiles:
                    version = "yuesense-subtitle-" + profile.removeprefix("legacy-")
                    name = f"{batch}-{idx}-{profile}"
                    result = transcribe(runtime,version,6,audio,
                                        lambda *_:None,lambda:False,mode="balanced",
                                        use_neural=not profile.startswith("legacy"))
                    cues = generate(result["original_segments"],duration,result["cantonese"],
                                    result["speech_ms"],result.get("quiet_ms",[])) if result else []
                    if cues:
                        text = render(cues,"srt",duration)
                        (out/(name+".srt")).write_text(text,encoding="utf8")
                        (out/(name+"-speakers.txt")).write_text(
                            "\n".join(f"{c.start} {c.end} {c.speaker} {c.text}" for c in cues),encoding="utf8")
                        cues = reference(text,duration)
                    m = score(refs,cues,script)
                    m["duration"] = duration
                    m["aligned"] = result["aligned"] if result else 0
                    m["segments"] = len(result["original_segments"]) if result else 0
                    m["gap_ms"] = sum(max(0,min(c.end,b)-max(c.start,a)) for c in cues for a,b in gaps)
                    details[name] = m
                    print(name,m["errors"],m["chars"],m["aligned"],m["segments"],flush=True)
                    save_json(out/"details.json",details)
    report = {}
    for batch in [*batches,"all"]:
        for profile in profiles:
            metrics = [v for k,v in details.items() if k.split("-",2)[2]==profile and
                       (batch=="all" or k.startswith(batch+"-"))]
            if metrics:
                report[batch+"-"+profile] = aggregate(metrics)
    save_json(out/"summary.json",report)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--isolated",action="store_true")
    parser.add_argument("--neural-only",action="store_true")
    parser.add_argument("--versions", nargs="+", choices=["v1","v3","v4","v5","v51"],
                        default=["v1","v3","v4"])
    args = parser.parse_args()
    if not args.run.isalnum():
        parser.error("Use an alphanumeric run name")
    evaluate(Path("runs/real-scenes")/args.run,args.isolated,args.neural_only,args.versions)
