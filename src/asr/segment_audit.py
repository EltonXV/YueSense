"""Local-only replay of archived desktop inputs. Never overwrite baseline files."""
import json
from html import unescape
from pathlib import Path
import wave

from . import WhisperCpp
from .subtitle_bench import Candidate
from ..pipeline import _join
from ..desktop.service import transcribe
from ..dataset import read_rows
from ..subtitles import Cue, generate, parse_time, render, validate
from .metrics import normalize, distance
from .experiment import save_json


def isolated(out):
    """Compare HF and desktop Q8 on the exact same original recordings."""
    out.mkdir(parents=True, exist_ok=False)
    data = read_rows("data/dialogue.jsonl","manifest")
    base = Path("runs/subtitle-bench/yuesense-subtitle-v1")
    runtime = Candidate(Path.cwd())
    for v in (1,3):
        model = WhisperCpp(runtime.model(f"yuesense-subtitle-v{v}"), runtime.exe)
        hf = read_rows(f"runs/subtitle-mix-v{v}/asr.jsonl","predictions")
        for source,info in json.loads((base/"metrics.json").read_text()).items():
            texts = {uid:_join(model(Path("data")/data[uid]["audio"])) for uid in info["ids"]}
            gold = normalize("".join(data[i]["text"] for i in texts))
            reference = normalize("".join(hf[i]["asr_text"] for i in texts))
            print(v,source,"HF",distance(gold,reference),"Q8",
                  distance(gold,normalize("".join(texts.values()))),flush=True)
            save_json(out/f"isolated-{source}{v}.json",texts)


def inspect_srt(path, duration, gaps, gold):
    """Read actual SRT back. Only the inserted gaps have known silence labels."""
    cues = []
    for block in path.read_text(encoding="utf-8-sig").strip().split("\n\n"):
        _, line, text = block.split("\n",2)
        start,end = map(parse_time,line.split(" --> "))
        cues.append(Cue(start,end,unescape(text)))
    validate(cues,duration)
    overlap = sum(max(0,min(c.end,b)-max(c.start,a)) for c in cues for a,b in gaps)
    text = normalize("".join(c.text for c in cues))
    return dict(cues=len(cues),short=sum(c.end-c.start < 800 for c in cues),
                errors=distance(gold,text),silence_ms=overlap)


def summarize(out):
    rows = read_rows("data/dialogue.jsonl","manifest")
    scores = json.loads((out/"scores.json").read_text())
    report = {}
    for name, score in scores.items():
        folder = Path("runs/subtitle-bench")/("yuesense-subtitle-"+name[-2:])
        turns = name.startswith("turns")
        info = json.loads((folder/("turns.json" if turns else "metrics.json")).read_text())
        if not turns:
            info = info[name[:-2]]
        gold = normalize("".join(rows[i]["text"] for i in info["ids"]))
        frames = 0
        gaps = []
        for uid in info["ids"]:
            frames += round(rows[uid]["duration"]*16000)
            gaps.append((round(frames/16),round(frames/16)+1000))
            frames += 16000
        old = folder/("turns.srt" if turns else name[:-2]+"dev.srt")
        before = inspect_srt(old,round(frames/16),gaps,gold)
        after = inspect_srt(out/(name+".srt"),round(frames/16),gaps,gold)
        if before["errors"] != score["old"] or after["errors"] != score["raw_errors"] or not score["text_preserved"]:
            raise ValueError(f"Inconsistent subtitle transcription for {name}")
        report[name] = dict(before=before,after=after)
        print(name,before,after)
    if len(report) != 6:
        raise ValueError("Incomplete replay")
    save_json(out/"timing.json",report)


def audit(out):
    archive = Path("runs/subtitle-bench")
    rows = read_rows("data/dialogue.jsonl","manifest")
    out.mkdir(parents=True, exist_ok=False)
    runtime = Candidate(Path.cwd())
    scores = {}
    for source in ("cv21-", "fleurs-", "turns"):
        for version in ("v1","v3"):
            key = "yuesense-subtitle-"+version
            folder = archive/key
            turns = source == "turns"
            info = json.loads((folder/("turns.json" if turns else "metrics.json")).read_text())
            if not turns:
                info = info[source]
            audio = archive/"turns.wav" if turns else folder/(source+"dev.wav")
            with wave.open(str(audio)) as f:
                duration = round(f.getnframes()/16)
                for uid in info["ids"]:
                    with wave.open(str(Path("data")/rows[uid]["audio"])) as original:
                        n = original.getnframes()
                        if f.readframes(n) != original.readframes(n) or f.readframes(16000) != bytes(32000):
                            raise ValueError(f"Unexpected replay data at {uid}")
                if f.tell() != f.getnframes():
                    raise ValueError("Extra samples")
            gold = normalize("".join(rows[i]["text"] for i in info["ids"]))
            result = transcribe(runtime,key,6,audio,lambda *_:None,lambda:False)
            cues = generate(result["original_segments"],duration,result["cantonese"],result["speech_ms"],
                            result.get("quiet_ms",[]))
            raw = normalize(result["cantonese"])
            hyp = normalize("".join(c.text for c in cues))
            name = source+version
            (out/(name+".srt")).write_text(render(cues,"srt",duration),encoding="utf8")
            save_json(out/(name+".json"),result)
            scores[name] = dict(reference=len(gold),old=info["errors"],windows=len(result["original_segments"]),
                                raw_errors=distance(gold,raw),subtitle_errors=distance(gold,hyp),
                                text_preserved=raw==hyp,cues=len(cues))
            print(name,scores[name],flush=True)
            save_json(out/"scores.json",scores)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--isolated",action="store_true")
    parser.add_argument("--summarize",action="store_true")
    args = parser.parse_args()
    (summarize if args.summarize else isolated if args.isolated else audit)(args.out)
