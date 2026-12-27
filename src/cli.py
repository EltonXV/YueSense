import argparse
import json
from pathlib import Path
import sys

from .asr import WhisperCpp
from .asr.long_audio import Segmented, MODES as VAD_MODES
from .asr.metrics import evaluate
from .dataset import SPLITS, join_targets, read_rows, select_split, training_pairs
from .pipeline import MODES, YueSense
from .rewrite import LocalRewriter


def parser():
    root = argparse.ArgumentParser(prog="yuesense")
    commands = root.add_subparsers(dest="action", required=True)
    for action in ("check", "pairs", "score", "analyze", "predict", "transcribe", "rewrite"):
        cmd = commands.add_parser(action)
        if action in ("check", "pairs", "score", "analyze", "predict"):
            cmd.add_argument("manifest", type=Path)
        if action in ("check", "pairs"):
            cmd.add_argument("targets", type=Path, nargs="?" if action == "check" else None)
        if action in ("score", "analyze", "predict"):
            cmd.add_argument("--split", choices=SPLITS, default="dev")
        if action in ("predict", "transcribe"):
            cmd.add_argument("--model", type=Path, required=True)
            cmd.add_argument("--executable", default="whisper-cli")
            cmd.add_argument("--vad", choices=VAD_MODES, default="balanced" if action == "transcribe" else None)
        if action in ("pairs", "predict", "analyze"):
            cmd.add_argument("--out", type=Path, required=True)
        if action in ("rewrite", "transcribe"):
            cmd.add_argument("--rewrite-dir", type=Path, default=Path("models/rewrite"))
        if action == "rewrite":
            cmd.add_argument("text")
        if action in ("score", "analyze"):
            cmd.add_argument("predictions", type=Path)
        if action == "analyze":
            cmd.add_argument("--partial", action="store_true")
            cmd.add_argument("--basic", action="store_true")
        if action == "predict":
            cmd.add_argument("--version", required=True)
        if action == "transcribe":
            cmd.add_argument("audio", type=Path)
            cmd.add_argument("--segments", action="store_true")
            cmd.add_argument("--mode", choices=MODES, default="cantonese")
    return root


def save_rows(path, rows):
    if not rows:
        raise ValueError("没有可导出的记录")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"file": str(path), "count": len(rows)}


def run(args):
    if args.action == "rewrite":
        return {"chinese": LocalRewriter(args.rewrite_dir).rewrite(args.text)}
    if args.action in ("predict", "transcribe"):
        asr = WhisperCpp(args.model, args.executable)
        if args.vad is not None:
            asr = Segmented(asr, args.vad)
        if args.action == "transcribe":
            if args.segments and args.mode == "chinese":
                raise ValueError("粤语分段时间需配合 cantonese 或 both 模式")
            rewrite = None if args.mode == "cantonese" else LocalRewriter(args.rewrite_dir).rewrite
            result = YueSense(asr, rewrite).transcribe(args.audio, args.mode)
            if args.segments:
                result["original_segments"] = asr.segments
            return result

    manifest = read_rows(args.manifest, "manifest")
    if args.action in ("check", "pairs"):
        targets = join_targets(manifest, args.targets) if args.targets else {}
        pairs = list(training_pairs(manifest, targets))
        if args.action == "pairs":
            return save_rows(args.out, pairs)
        return {"splits": {s: sum(r["split"] == s for r in manifest.values()) for s in SPLITS},
                "unpaired": len(manifest) - len(targets),
                "pending": sum(not t["reviewed"] for t in targets.values()),
                "train_pairs": len(pairs)}

    subset = select_split(manifest, args.split)
    if args.action == "analyze":
        from .asr.analyze import analyze
        return analyze(subset, read_rows(args.predictions, "predictions"), args.out,
                       partial=args.partial, linguistic=not args.basic)
    if args.action == "score":
        return evaluate(subset, read_rows(args.predictions, "predictions"))
    pipeline = YueSense(asr)
    rows = []
    for key, row in subset.items():
        text = pipeline.transcribe(args.manifest.parent / row["audio"])["cantonese"]
        rows.append({"id": key, "asr_text": text, "model_version": args.version})
    return save_rows(args.out, rows)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"YueSense: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0
