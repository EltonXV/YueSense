"""Offline single-clip inference for the original HF checkpoint or a LoRA run."""
import argparse
import json
from pathlib import Path
import wave

from .train import decode, read_audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/whisper-base"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--check-merge", action="store_true")
    args = parser.parse_args()
    if args.check_merge and not args.adapter:
        parser.error("--check-merge requires --adapter")
    with wave.open(str(args.audio), "rb") as f:
        duration = f.getnframes() / f.getframerate()
    pcm = read_audio(args.audio.parent, dict(audio=args.audio.name, duration=duration, text=""))
    if not any(pcm):
        print(json.dumps({"cantonese": ""}))
        return

    import numpy as np
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(args.model, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, local_files_only=True)
    if args.adapter:
        from peft import PeftModel
        adapter = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
        adapter.eval()
    model.to(device).eval()
    samples = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
    inputs = processor.feature_extractor(samples, sampling_rate=16000, return_tensors="pt",
                                         return_attention_mask=True).to(device)
    text = decode(model, processor, inputs)
    if args.check_merge and decode(adapter.merge_and_unload(safe_merge=True), processor, inputs) != text:
        raise RuntimeError("Decoded text changed after merge")
    print(json.dumps({"cantonese": text}, ensure_ascii=False))


if __name__ == "__main__":
    main()
