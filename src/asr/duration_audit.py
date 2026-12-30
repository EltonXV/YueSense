"""Replay archived pre-adjustment cues, holding text, voice IDs and ASR cuts fixed."""
from pathlib import Path
import json
import tempfile
import wave

from .experiment import save_json
from .group_compare import read
from .neural import Neural
from .real_scenes import aggregate, reference, score
from .scene_stress import join
from ..subtitles import Cue, adaptive_duration, render, validate


def replay(out):
    from opencc import OpenCC
    convert = OpenCC("t2s").convert
    out.mkdir(parents=True,exist_ok=False)
    archive = Path("runs/real-scenes/multiFinal")
    baseline = json.loads((archive/"details.json").read_text())
    batches = {"original":[r for r in read("wsyue")+read("holdout") if r["scene"]=="group"],
               "extra":read("extra"),"blind":read("blind")}
    result = {}
    for batch,rows in batches.items():
        with tempfile.TemporaryDirectory(dir=out) as folder:
            audio = Path(folder)/"audio.wav"
            refs,duration,gaps = join(rows,audio)
            neural = Neural("models/scene-tools")
            speech = []
            with wave.open(str(audio)) as wav:
                neural.plan(wav,lambda:None,lambda *_:None,speech)
            for version in ("v1","v3"):
                name = batch+"-0-"+version
                lines = (archive/(name+"-speakers.txt")).read_text(encoding="utf8").splitlines()
                old = [Cue(int(a),int(b),t,s) for a,b,s,t in (line.split(" ",3) for line in lines)]
                validate(old,duration)
                before = score(refs,old,convert)
                if any(baseline[name][k]!=v for k,v in before.items()):
                    raise ValueError("Archived baseline mismatch")
                new = adaptive_duration(old,duration,speech,neural.quiet)
                if [(c.speaker,c.text) for c in old] != [(c.speaker,c.text) for c in new]:
                    raise ValueError("Content changed")
                dest = out/(name+".srt")
                dest.write_text(render(new,"srt",duration),encoding="utf8")
                restored = reference(dest.read_text(encoding="utf8"),duration)
                after = score(refs,restored,convert)
                if before["errors"]!=after["errors"]:
                    raise ValueError("CER changed")
                for scores,cues in ((before,old),(after,restored)):
                    scores["gap_ms"] = sum(max(0,min(c.end,b)-max(c.start,a)) for c in cues for a,b in gaps)
                result[name] = {"before":before,"after":after}
                print(name,before["short"],after["short"],before["gap_ms"],after["gap_ms"],flush=True)
    save_json(out/"details.json",result)
    totals = {}
    for version in ("v1","v3"):
        for stage in ("before","after"):
            items = [r[stage] for name,r in result.items() if name.endswith(version)]
            metrics = aggregate(items)
            metrics.update({k:sum(r[k] for r in items) for k in ("short","cues","gap_ms")})
            totals[version+"-"+stage] = metrics
            print(version,stage,metrics)
    save_json(out/"summary.json",totals)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    name = parser.parse_args().run
    if not name.isalnum():
        parser.error("Use a local alphanumeric run name")
    replay(Path("runs/real-scenes")/name)
