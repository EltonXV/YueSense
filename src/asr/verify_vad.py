"""Reproduce the Q8 short-clip comparison and long-audio smoke test on dev only."""
import argparse
import json
from pathlib import Path
import wave

from ..dataset import read_rows, select_split
from ..pipeline import YueSense
from . import WhisperCpp
from .analyze import analyze
from .experiment import save_json
from .long_audio import Segmented, RATE
from .metrics import evaluate


def run(root, baseline, out, model, executable):
    dev = select_split(read_rows(root / "manifest.jsonl", "manifest"), "dev")
    predictions = read_rows(baseline, "predictions")
    if len(predictions) < 24 or not predictions.keys() <= dev.keys():
        raise ValueError("需要至少 24 条 dev 集预测")
    ref = {k: dev[k] for k in predictions}
    before = evaluate(ref, predictions)
    if before["model_version"] != model.stem:
        raise ValueError("基准的模型版本与模型文件名不一致")
    out.mkdir(parents=True, exist_ok=False)
    engine = Segmented(WhisperCpp(model, executable))
    pipeline = YueSense(engine)
    combined = out / "long.wav"
    bounds = []
    with wave.open(str(combined), "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", ""))
        for row in list(ref.values())[:24]:
            with wave.open(str(root / row["audio"]), "rb") as source:
                if source.getparams()[:3] != (1, 2, RATE):
                    raise ValueError(row["audio"])
                start = target.getnframes()
                target.writeframes(source.readframes(source.getnframes()))
                bounds.append((start / RATE, target.getnframes() / RATE))
                target.writeframes(bytes(RATE * 2))
    result = pipeline.transcribe(combined)
    long_count = len(engine.segments)
    save_json(out / "long.json", dict(**result, original_segments=engine.segments))
    aligned = len(engine.segments) == len(bounds) and all(
        s["start_ms"] < end*1000 and s["end_ms"] > start*1000
        for (start, end), s in zip(bounds, engine.segments)
    )
    path = out / "balanced.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for i, (key, row) in enumerate(ref.items(), 1):
            text = pipeline.transcribe(root / row["audio"])["cantonese"]
            item = dict(id=key, asr_text=text, model_version=model.stem+"-balanced")
            stream.write(json.dumps(item, ensure_ascii=False)+"\n")
            if i % 20 == 0:
                print(f"{i}/{len(ref)}", flush=True)
    after = analyze(ref, read_rows(path, "predictions"), out / "analysis")
    summary = dict(baseline=before, balanced=after, segments=long_count,
                   long_aligned=aligned)
    save_json(out / "verification.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/cv21"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/cpp-cv21/q8_0.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/yuesense-cv21/q8_0.bin"))
    parser.add_argument("--executable", type=Path, default=Path("build/whisper-v1.8.2/whisper-cli.exe"))
    print(run(**vars(parser.parse_args())))
