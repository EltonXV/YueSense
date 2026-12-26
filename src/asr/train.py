"""Whisper Base, batch 1 + gradient accumulation. No implicit model downloads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import wave

from ..dataset import read_rows, select_split
from .metrics import evaluate


def read_audio(root, row):
    path = root / row["audio"]
    with wave.open(str(path), "rb") as f:
        frames = f.getnframes()
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path}: expected mono PCM16 16kHz")
        if not 0 < frames <= 30 * 16000 or abs(frames / 16000 - row["duration"]) > 0.1:
            raise ValueError(f"{path}: incorrect duration or clip exceeds 30 seconds")
        pcm = f.readframes(frames)
        if len(pcm) != frames * 2 or (row["text"].strip() and pcm.count(0) == len(pcm)):
            raise ValueError(f"{path}: truncated or silent labelled speech")
    return pcm


def prepare(manifest, smoke=False):
    records = read_rows(manifest, "manifest")
    train = list(select_split(records, "train").values())
    dev = {} if smoke else select_split(records, "dev")
    if smoke:
        train = train[:32]
    if not any(row["text"].strip() for row in train):
        raise ValueError("No training transcripts")
    if dev and not any(row["text"].strip() for row in dev.values()):
        raise ValueError("No dev transcripts")
    seen = {}
    for row in [*train, *dev.values()]:
        pcm = read_audio(manifest.parent, row)
        digest = hashlib.sha256(pcm).digest()
        if seen.setdefault(digest, row["split"]) != row["split"]:
            raise ValueError(f"Identical audio across splits: {row['id']}")
    return train, dev


def decode(model, processor, inputs):
    # Whisper checkpoints may include a legacy forced decoder prefix.
    from copy import deepcopy
    generation = deepcopy(model.generation_config)
    generation.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    ids = model.generate(input_features=inputs.input_features, attention_mask=inputs.attention_mask,
                         generation_config=generation, language="zh", task="transcribe",
                         use_cache=True, do_sample=False, num_beams=1, max_new_tokens=224)
    return processor.batch_decode(ids, skip_special_tokens=True)[0]


def train_model(args, train, dev):
    import numpy as np
    import torch
    import transformers
    import peft
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    processor = WhisperProcessor.from_pretrained(args.model, local_files_only=True,
                                                  language="zh", task="transcribe")
    base = WhisperForConditionalGeneration.from_pretrained(args.model, local_files_only=True)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = peft.LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                             target_modules=["q_proj", "v_proj"], bias="none")
    model = peft.get_peft_model(base, config).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128)
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(vars(args), train_count=len(train), dev_count=len(dev),
                    sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                    device=torch.cuda.get_device_name() if amp else device,
                    trainable=sum(p.numel() for p in parameters))

    def save(name, obj):
        (args.out / name).write_text(json.dumps(obj, ensure_ascii=False, default=str, indent=2), encoding="utf-8")

    save("config.json", metadata)
    print(metadata, flush=True)

    def features(row):
        audio = np.frombuffer(read_audio(args.manifest.parent, row), dtype="<i2").astype("float32") / 32768
        return processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt",
                                           return_attention_mask=True).to(device)

    def loss_for(row):
        ids = processor.tokenizer(row["text"].strip(), return_tensors="pt").input_ids
        if ids[0, 0].item() != base.config.decoder_start_token_id or ids.size(1)-1 > base.config.max_target_positions:
            raise ValueError(f"Invalid token sequence for {row['id']}")
        # Batch size one, no label padding. Whisper shifts labels internally.
        x = features(row)
        with torch.autocast(device_type=device, enabled=amp):
            return model(input_features=x.input_features, attention_mask=x.attention_mask,
                         labels=ids[:, 1:].to(device)).loss

    @torch.no_grad()
    def evaluate_dev(step):
        model.eval()
        predictions = {}
        for key, row in dev.items():
            text = decode(base, processor, features(row))
            predictions[key] = dict(id=key, asr_text=text, model_version=f"{args.out.name}-{step}")
        metrics = evaluate(dev, predictions)
        if metrics["cer"] is None:
            raise ValueError("Cannot select by CER without reference characters")
        return metrics, predictions

    step = 0
    history = []
    best = math.inf
    if dev:
        baseline, _ = evaluate_dev(0)
        save("baseline.json", baseline)
    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(train)
        for start in range(0, len(train), args.accumulate):
            group = train[start:start + args.accumulate]
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for row in group:
                value = loss_for(row) / len(group)
                scaler.scale(value).backward()
                loss += value.detach().item()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
            if norm == 0 or not math.isfinite(loss):
                raise RuntimeError("Invalid training loss or zero LoRA gradients")
            scaler.step(optimizer)
            scaler.update()
            step += 1
            record = dict(epoch=epoch+1, step=step, loss=loss, grad_norm=norm)
            history.append(record)
            print(record, flush=True)
        if dev:
            metrics, predictions = evaluate_dev(step)
            history[-1]["dev"] = metrics
            print(metrics, flush=True)
            if metrics["cer"] >= best:
                continue
            best = metrics["cer"]
            with (args.out / "asr.jsonl").open("w", encoding="utf-8") as f:
                for prediction in predictions.values():
                    print(json.dumps(prediction, ensure_ascii=False), file=f)
        model.save_pretrained(args.out / "adapter", save_embedding_layers=False)
    save("metrics.json", dict(history=history, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if amp else 0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/whisper-base"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use up to 32 train clips only, skip dev evaluation")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--accumulate", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.accumulate) < 1 or not 0 < args.lr < math.inf:
        parser.error("epochs, accumulate and lr must be positive")
    if not args.check_only and (not args.out or args.out.exists() or not args.model.is_dir()):
        parser.error("Specify a new --out directory and an existing local --model")
    train, dev = prepare(args.manifest, args.smoke)
    print(f"train={len(train)}, dev={len(dev)}", flush=True)
    if not args.check_only:
        train_model(args, train, dev)


if __name__ == "__main__":
    main()
