"""Configuration, scheduling, and local experiment records for Whisper training."""
import argparse
import json
import math
from pathlib import Path


def options(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--model", type=Path, default=Path("models/whisper-base"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--init-adapter", type=Path, help="Initialize trainable LoRA weights with a fresh optimizer")
    parser.add_argument("--smoke", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue from OUT/last.pt")
    parser.add_argument("--pause-after", type=int, help="Pause at this absolute optimizer step")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--accumulate", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--schedule", choices=["linear", "constant"], default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--patience", type=int, default=0, help="Dev epochs without improvement, 0 disables")
    initial = parser.parse_args(argv)
    if initial.config:
        import yaml
        try:
            config = yaml.safe_load(initial.config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            parser.error(str(exc))
        if not isinstance(config, dict):
            parser.error("Expected a YAML mapping")
        for key, value in config.items():
            if key in ("manifest", "model", "out", "init_adapter"):
                if not isinstance(value, str) or not value.strip():
                    parser.error(f"Expected a path for {key}")
                config[key] = Path(value)
            elif key in ("epochs", "accumulate", "seed", "save_every", "patience", "batch_size", "eval_batch_size"):
                if type(value) is not int:
                    parser.error(f"Expected an integer for {key}")
            elif key in ("lr", "warmup_ratio"):
                if type(value) not in (float, int):
                    parser.error(f"Expected a number for {key}")
            elif key in ("smoke", "tensorboard", "deterministic", "checkpointing"):
                if type(value) is not bool:
                    parser.error(f"Expected a boolean for {key}")
            elif key != "schedule" or value not in ("linear", "constant"):
                parser.error(f"Unknown or invalid YAML option: {key}")
        parser.set_defaults(**config)
    args = parser.parse_args(argv)
    if not args.manifest or not args.manifest.is_file():
        parser.error("Specify an existing manifest")
    if min(args.epochs, args.accumulate, args.save_every, args.batch_size, args.eval_batch_size) < 1 or not 0 < args.lr < math.inf:
        parser.error("epochs, accumulate, save_every and lr must be positive")
    if not 0 <= args.warmup_ratio < 1 or args.patience < 0:
        parser.error("Invalid warmup_ratio or patience")
    if args.pause_after is not None and args.pause_after < 1:
        parser.error("pause-after must be positive")
    if not args.check_only:
        if args.init_adapter and not all((args.init_adapter / name).is_file()
                                         for name in ("adapter_config.json", "adapter_model.safetensors")):
            parser.error("Expected an existing local LoRA adapter with safetensors weights")
        if not args.out or not args.model.is_dir():
            parser.error("Specify --out and an existing local --model")
        if args.resume and not (args.out / "last.pt").is_file():
            parser.error("Missing last.pt in --out")
        if not args.resume and args.out.exists():
            parser.error("Use a new --out or specify --resume")
    return args


def learning_rate(args, index, total):
    """Schedule indexed by completed optimizer updates, independent of microbatches."""
    warmup = min(math.ceil(total * args.warmup_ratio), total - 1)
    if index < warmup:
        return args.lr * (index + 1) / warmup
    if args.schedule == "linear":
        return args.lr * (total - index) / (total - warmup)
    return args.lr


def atomic_text(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def save_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, default=str, indent=2, allow_nan=False))


def report(out, history, status, total):
    peak = max(r["peak_mib"] for r in history)
    evaluated = [r for r in history if "dev" in r]
    save_json(out / "metrics.json", dict(status=status, history=history, peak_allocated_mib=peak))
    lines = ["# YueSense 训练记录", "", f"状态 {status} · 优化器更新 {len(history)}/{total} · "
             f"PyTorch 张量峰值 {peak:.1f} MiB", ""]
    if evaluated:
        best = min(evaluated, key=lambda r: r["dev"]["cer"])
        original = json.loads((out / "baseline.json").read_text(encoding="utf-8"))
        lines.append(f"训练前 CER {original['cer']:.2%}，最佳微调 CER {best['dev']['cer']:.2%}"
                     f"（第 {best['epoch']} 轮）。")
    else:
        lines.append("尚无独立验证结果，训练损失不能用于判断泛化能力。")
    lines.extend(["", "|轮次|更新步|最近一组损失|学习率|梯度范数|dev CER|",
                  "|---:|---:|---:|---:|---:|---:|"])
    for row in {r["epoch"]: r for r in history}.values():
        cer = format(row["dev"]["cer"], ".2%") if "dev" in row else "—"
        lines.append(f"|{row['epoch']}|{row['step']}|{row['loss']:.4f}|{row['lr']:.3g}|"
                     f"{row['grad_norm']:.4f}|{cer}|")
    atomic_text(out / "report.md", "\n".join(lines) + "\n")
