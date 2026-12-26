"""Compare local whisper.cpp builds on a fixed set, excluding model startup from warm timings."""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

from . import segments_from_json
from .experiment import save_json, atomic_text
from .metrics import evaluate
from .verify_cv21 import heldout


def measure(exe, model, threads, rows, root, out):
    import psutil
    with tempfile.TemporaryDirectory(dir=out) as folder:
        prefixes = [str(Path(folder)/str(i)) for i in range(len(rows))]
        args = [str(exe), "-m", str(model), "-ng", "-t", str(threads), "-l", "zh", "-oj",
                "-bs", "1", "-bo", "1", "-nf", "-nt"]
        for row, prefix in zip(rows, prefixes):
            args.extend(["-f", str(root/row["audio"]), "-of", prefix])
        last = time.perf_counter()
        peak = 0
        timings = []
        with (out/(model.stem+".log")).open("wb") as log:
            with subprocess.Popen(args, stderr=log, stdout=subprocess.DEVNULL) as process:
                info = psutil.Process(process.pid)
                while process.poll() is None:
                    try:
                        memory = info.memory_info()
                        peak = max(peak, getattr(memory, "peak_wset", memory.rss))
                    except psutil.NoSuchProcess:
                        pass
                    if len(timings) < len(rows) and Path(prefixes[len(timings)]+".json").is_file():
                        now = time.perf_counter()
                        timings.append(now-last)
                        last = now
                    time.sleep(0.005)
                if process.returncode:
                    raise RuntimeError(f"whisper-cli failed; see {log.name}")
        if len(timings) == len(rows)-1:
            timings.append(time.perf_counter()-last)
        if len(timings) != len(rows):
            raise RuntimeError(f"Cannot measure all output times: {len(timings)}")
        preds = {}
        for row, prefix in zip(rows, prefixes):
            payload = json.loads(Path(prefix+".json").read_text(encoding="utf-8-sig"))
            key = row["id"]
            preds[key] = dict(id=key, asr_text=" ".join(segments_from_json(payload, timestamps=False)), model_version=model.stem)
        atomic_text(out/(model.stem+".jsonl"), "".join(json.dumps(p, ensure_ascii=False)+"\n" for p in preds.values()))
        metrics = evaluate({r["id"]: r for r in rows}, preds)
        warm = timings[1:]
        seconds = sum(r["duration"] for r in rows[1:])
        metrics.update(bytes=model.stat().st_size, peak_mib=peak/2**20, first_clip_sec=timings[0],
                       warm_audio_sec=seconds, warm_sec=sum(warm), rtf=sum(warm)/seconds,
                       median_sec=median(warm), p95_sec=sorted(warm)[int(0.95*len(warm))])
        return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=Path("build/whisper-v1.8.2/whisper-cli.exe"))
    parser.add_argument("--models", type=Path, default=Path("models/yuesense-cv21"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--count", type=int, default=160)
    args = parser.parse_args()
    if not 2 <= args.count <= 200 or args.threads < 1:
        parser.error("Use 2 to 200 clips and a positive thread count")
    root = Path("data/cv21")
    rows = list(heldout(root, args.count).values())
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for name in ("f16", "q8_0", "q5_0"):
        result = measure(args.exe, args.models/(name+".bin"), args.threads, rows, root, args.out)
        results[name] = result
        result["delta_pp"] = 100*(result["cer"]-results["f16"]["cer"])
        print(result, flush=True)
        save_json(args.out/"results.json", dict(threads=args.threads, results=results))


if __name__ == "__main__":
    main()
