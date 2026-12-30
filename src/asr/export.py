"""Merge YueSense LoRA, then use whisper.cpp's official HF converter and quantizer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .experiment import save_json
from .train import decode_batch, read_audio
from .verify_cv21 import heldout


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(run, out, tools):
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    base = Path(config["model"])
    fingerprint = hashlib.sha256()
    for file in sorted(base.iterdir()):
        if file.suffix in (".json", ".txt", ".safetensors", ".bin"):
            fingerprint.update(file.name.encode())
            fingerprint.update(bytes.fromhex(digest(file)))
    if fingerprint.hexdigest() != config["model_sha256"]:
        raise ValueError("Base model differs from the training checkpoint")
    out.mkdir(parents=True, exist_ok=False)
    hf = out / "hf"
    processor = WhisperProcessor.from_pretrained(base, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(base, local_files_only=True)
    adapter = PeftModel.from_pretrained(model, run/"adapter", local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter.to(device).eval()
    root = Path(config["manifest"]).parent
    if config.get("init_adapter"):
        from ..dataset import read_rows, select_split
        dev = select_split(read_rows(config["manifest"], "manifest"), "dev")
        clips = dict(list(dev.items())[:10] + list(dev.items())[-10:])
    else:
        clips = heldout(root, 20)
    audio = [np.frombuffer(read_audio(root, row), dtype="<i2").astype("float32")/32768
             for row in clips.values()]
    inputs = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt",
                                         return_attention_mask=True).to(device)
    before = decode_batch(model, processor, inputs)
    merged = adapter.merge_and_unload(safe_merge=True).eval()
    after = decode_batch(merged, processor, inputs)
    matches = sum(a == b for a, b in zip(before, after, strict=True))
    print("Merge matches", matches, "/", len(after), flush=True)
    if matches != len(before):
        raise RuntimeError("Inspect merge differences before converting")
    merged.generation_config.forced_decoder_ids = None
    merged.generation_config.language = "zh"
    merged.generation_config.task = "transcribe"
    merged.cpu().save_pretrained(hf, safe_serialization=True)
    processor.save_pretrained(hf)
    for name in ("added_tokens.json", "vocab.json", "merges.txt"):
        if not (hf/name).exists():
            (hf/name).write_bytes((base/name).read_bytes())
    with tempfile.TemporaryDirectory() as folder:
        assets = Path(folder)/"whisper/assets"
        assets.mkdir(parents=True)
        mel = processor.feature_extractor.mel_filters.T.astype("float32")
        np.savez(assets/"mel_filters.npz", **{f"mel_{len(mel)}": mel})
        with (out/"convert.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(tools/"convert-h5-to-ggml.py"), str(hf), folder, str(out)],
                           check=True, stdout=log, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    (out/"ggml-model.bin").rename(out/"f16.bin")
    for precision in ("q8_0", "q5_0"):
        with (out/f"{precision}.log").open("w", encoding="utf-8") as log:
            subprocess.run([str((tools/"quantize.exe").resolve()), "f16.bin", precision+".bin", precision],
                           cwd=out, check=True, stdout=log, stderr=subprocess.STDOUT)
    stats = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(out.glob("*.bin"))}
    save_json(out/"export.json", dict(merge_matches=matches, clip_ids=list(clips), artifacts=stats,
              adapter_sha256=digest(run/"adapter/adapter_model.safetensors"), hf_sha256=digest(hf/"model.safetensors")))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/cv21-base-v1"))
    parser.add_argument("--tools", type=Path, default=Path("build/whisper-v1.8.2"))
    parser.add_argument("--out", type=Path, default=Path("models/yuesense-cv21"))
    args = parser.parse_args()
    export(args.run, args.out, args.tools)
