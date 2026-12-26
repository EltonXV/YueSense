"""Reload the best adapter and compare with the base on unseen CV21 dev clips."""
import argparse
import json
from pathlib import Path
import random

from ..dataset import read_rows, select_split
from .experiment import atomic_text, save_json
from .metrics import evaluate, normalize
from .train import decode_batch, read_audio


def heldout(root, count):
    selected = select_split(read_rows(root / "fit.jsonl", "manifest"), "dev")
    all_dev = select_split(read_rows(root / "manifest.jsonl", "manifest"), "dev")
    excluded = {normalize(r["text"]) for r in selected.values()}
    eligible = sorted(k for k, r in all_dev.items() if k not in selected and normalize(r["text"]) not in excluded)
    return {k: all_dev[k] for k in random.Random(73).sample(eligible, count)}


def verify(run, count):
    import numpy as np
    from peft import PeftModel
    import torch
    from tqdm import tqdm
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    stats = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if stats["status"] not in ("completed", "early_stopped"):
        raise ValueError("Finish training before inspecting new dev clips")
    step = min((r for r in stats["history"] if "dev" in r), key=lambda r: r["dev"]["cer"])["step"]
    root = Path(config["manifest"]).parent
    references = heldout(root, count)
    batch_size = config["eval_batch_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(config["model"], local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(config["model"], local_files_only=True)
    model.to(device).eval()
    rows = list(references.values())

    @torch.inference_mode()
    def predict(net, batch):
        audio = [np.frombuffer(read_audio(root, row), dtype="<i2").astype("float32")/32768 for row in batch]
        inputs = processor.feature_extractor(audio, sampling_rate=16000, device=device,
                                             return_tensors="pt", return_attention_mask=True).to(device)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            return decode_batch(net, processor, inputs)

    def score(version):
        preds = {}
        for start in tqdm(range(0, count, batch_size), desc=version, mininterval=15):
            batch = rows[start:start+batch_size]
            for row, text in zip(batch, predict(model, batch), strict=True):
                key = row["id"]
                preds[key] = dict(id=key, asr_text=text, model_version=version)
        atomic_text(run / f"heldout-{version}.jsonl", "".join(
            json.dumps(p, ensure_ascii=False) + "\n" for p in preds.values()))
        return evaluate(references, preds), preds

    baseline, _ = score("base")
    adapter = PeftModel.from_pretrained(model, run / "adapter", local_files_only=True)
    adapter.to(device).eval()
    tuned, preds = score(f"step-{step}")
    # Compare ordinary FP32 inference with and without merge on one local clip.
    row = rows[0]
    samples = np.frombuffer(read_audio(root, row), dtype="<i2").astype("float32")/32768
    x = processor.feature_extractor(samples, sampling_rate=16000, return_tensors="pt",
                                   return_attention_mask=True).to(device)
    before = decode_batch(model, processor, x)
    merged = adapter.merge_and_unload(safe_merge=True).eval()
    after = decode_batch(merged, processor, x)
    result = dict(split="dev excluding tuning IDs and normalized sentences",
                  speakers=len({r["speaker"] for r in rows}), baseline=baseline, tuned=tuned,
                  relative_reduction=1-tuned["cer"]/baseline["cer"] if baseline["cer"] else None,
                  merge_match=before == after, merge_clip=row["id"],
                  empty_outputs=sum(not p["asr_text"].strip() for p in preds.values()))
    save_json(run / "heldout.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--count", type=int, default=512)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("count must be positive")
    verify(args.run, args.count)
