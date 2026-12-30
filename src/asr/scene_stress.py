"""Replay artificial long tracks from existing local references. Never count them as new sources."""
import json
from pathlib import Path
import tempfile
import wave

from .experiment import save_json
from .real_scenes import ROOT, SCENES, local_file, reference, score, aggregate
from .subtitle_bench import Candidate
from ..desktop.service import transcribe
from ..subtitles import Cue, generate, render


def join(rows,path):
    frames = 0
    references = []
    gaps = []
    with wave.open(str(path),"wb") as out:
        out.setparams((1,2,16000,0,"NONE",""))
        for i,r in enumerate(rows):
            if i:
                pause = (400,950,1600,700,1200)[(i-1)%5]
                gaps.append((round(frames/16),round(frames/16)+pause))
                out.writeframes(bytes(pause*32))
                frames += pause*16
            with wave.open(str(local_file(r["scene"],r["media"]))) as wav:
                if wav.getparams()[:3] != (1,2,16000):
                    raise ValueError("Expected mono 16k PCM16")
                n = wav.getnframes()
                out.writeframes(wav.readframes(n))
            labels = local_file(r["scene"],r["srt"]).read_text(encoding="utf8")
            offset = round(frames/16)
            references.extend(Cue(c.start+offset,c.end+offset,c.text)
                              for c in reference(labels,round(n/16)))
            frames += n
    return references,round(frames/16),gaps


def run(out):
    from opencc import OpenCC
    script = OpenCC("t2s").convert
    rows = [json.loads(line) for name in ("wsyue","holdout")
            for line in (ROOT/(name+".jsonl")).read_text(encoding="utf8").splitlines()]
    out.mkdir(parents=True,exist_ok=False)
    results = {"v1":[],"v3":[]}
    for scene in SCENES:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            path = Path(tmp)/"audio.wav"
            refs,duration,gaps = join([r for r in rows if r["scene"]==scene],path)
            for version in results:
                key = "yuesense-subtitle-"+version
                result = transcribe(Candidate(Path.cwd()),key,6,path,lambda *_:None,
                                    lambda:False,mode="balanced")
                cues = generate(result["original_segments"],duration,result["cantonese"],
                                result["speech_ms"],result.get("quiet_ms",[])) if result else []
                if cues:
                    (out/f"{scene}-{version}.srt").write_text(render(cues,"srt",duration),encoding="utf8")
                metrics = score(refs,cues,script)
                metrics["gap_ms"] = sum(max(0,min(c.end,b)-max(c.start,a)) for c in cues for a,b in gaps)
                metrics["duration"] = duration
                results[version].append(metrics)
                print(scene,version,metrics,flush=True)
                save_json(out/"details.json",results)
    save_json(out/"summary.json",{k:aggregate(v) for k,v in results.items()})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    name = parser.parse_args().run
    if not name.isalnum():
        parser.error("Use a local alphanumeric run name")
    run(Path("runs/real-scenes")/name)
