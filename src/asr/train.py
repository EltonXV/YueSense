"""Whisper Base with configurable minibatches and gradient accumulation."""
import hashlib
import json
import math
import os
import random
import wave

from ..dataset import read_rows, select_split
from .metrics import evaluate
from .experiment import atomic_text, learning_rate, options, report, save_json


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
        row["_pcm_sha256"] = digest.hex()
        if seen.setdefault(digest, row["split"]) != row["split"]:
            raise ValueError(f"Identical audio across splits: {row['id']}")
    return train, dev


def decode_batch(model, processor, inputs):
    # Whisper checkpoints may include a legacy forced decoder prefix.
    from copy import deepcopy
    generation = deepcopy(model.generation_config)
    generation.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    ids = model.generate(input_features=inputs.input_features, attention_mask=inputs.attention_mask,
                         generation_config=generation, language="zh", task="transcribe",
                         use_cache=True, do_sample=False, num_beams=1, max_new_tokens=224)
    return processor.batch_decode(ids, skip_special_tokens=True)


def decode(model, processor, inputs):
    return decode_batch(model, processor, inputs)[0]


def train_model(args, train, dev):
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import numpy as np
    import torch
    import transformers
    import peft
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.use_deterministic_algorithms(args.deterministic)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    processor = WhisperProcessor.from_pretrained(args.model, local_files_only=True,
                                                  language="zh", task="transcribe")
    attention = {"attn_implementation": "eager"} if args.deterministic else {}
    base = WhisperForConditionalGeneration.from_pretrained(args.model, local_files_only=True, **attention)
    base.config.use_cache = False
    if args.checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = peft.LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                             target_modules=["q_proj", "v_proj"], bias="none")
    if args.init_adapter:
        model = peft.PeftModel.from_pretrained(
            base, str(args.init_adapter), is_trainable=True, local_files_only=True
        ).to(device)
    else:
        model = peft.get_peft_model(base, config).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    fingerprint = hashlib.sha256()
    for path in sorted(args.model.glob("*")):
        if path.suffix in (".json", ".txt", ".safetensors", ".bin"):
            fingerprint.update(path.name.encode())
            with path.open("rb") as stream:
                fingerprint.update(hashlib.file_digest(stream, "sha256").digest())
    metadata = dict(vars(args), train_count=len(train), dev_count=len(dev),
                    sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    audio_sha256=hashlib.sha256("".join(
                        row["_pcm_sha256"] for row in [*train, *dev.values()]).encode()).hexdigest(),
                    torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                    device=torch.cuda.get_device_name() if amp else device,
                    model_sha256=fingerprint.hexdigest(),
                    trainable=sum(p.numel() for p in parameters))
    if args.init_adapter:
        metadata["init_sha256"] = hashlib.sha256(
            (args.init_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    else:
        metadata.pop("init_adapter", None)
    print(metadata, flush=True)

    def features(rows):
        audio = [np.frombuffer(read_audio(args.manifest.parent, row), dtype="<i2").astype("float32") / 32768
                 for row in rows]
        return processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt", device=device,
                                           return_attention_mask=True).to(device)

    def loss_for(rows):
        tokens = processor.tokenizer([row["text"].strip() for row in rows], padding=True, return_tensors="pt")
        ids = tokens.input_ids.masked_fill(tokens.attention_mask == 0, -100)
        if not ids[:, 0].eq(base.config.decoder_start_token_id).all() or ids.size(1)-1 > base.config.max_target_positions:
            raise ValueError(f"Invalid token sequence for batch starting with {rows[0]['id']}")
        x = features(rows)
        with torch.autocast(device_type=device, enabled=amp):
            return model(input_features=x.input_features, attention_mask=x.attention_mask,
                         labels=ids[:, 1:].to(device)).loss

    @torch.no_grad()
    def evaluate_dev(step):
        model.eval()
        predictions = {}
        rows = list(dev.values())
        for start in tqdm(range(0, len(rows), args.eval_batch_size), desc=f"dev@{step}", mininterval=10):
            batch = rows[start:start+args.eval_batch_size]
            x = features(batch)
            with torch.autocast(device_type=device, enabled=amp):
                texts = decode_batch(base, processor, x)
            for row, text in zip(batch, texts, strict=True):
                key = row["id"]
                predictions[key] = dict(id=key, asr_text=text, model_version=f"{args.out.name}-{step}")
        metrics = evaluate(dev, predictions)
        if metrics["cer"] is None:
            raise ValueError("Cannot select by CER without reference characters")
        return metrics, predictions

    from contextlib import ExitStack
    from tqdm import tqdm

    effective_batch = args.batch_size * args.accumulate
    per_epoch = math.ceil(len(train) / effective_batch)
    total = args.epochs * per_epoch
    checkpoint = args.out / "last.pt"
    mutable = {"out", "config", "resume", "pause_after", "tensorboard", "save_every", "check_only"}
    signature = {k: str(v) for k, v in metadata.items() if k not in mutable}
    history = []
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            changed = [k for k in signature if state["signature"].get(k) != signature[k]]
            raise ValueError(f"Incompatible run: {changed}")
        if state["status"] != "paused" and state["status"] != "running":
            raise ValueError("Run has already finished")
        with torch.no_grad():
            for name, p in trainable.items():
                p.copy_(state["weights"][name])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        torch.set_rng_state(state["rng"])
        if amp:
            torch.cuda.set_rng_state(state["cuda_rng"])
    else:
        save_json(args.out / "config.json", metadata)
        if dev:
            baseline, original = evaluate_dev(0)
            atomic_text(args.out / "baseline.jsonl", "".join(
                json.dumps(p, ensure_ascii=False) + "\n" for p in original.values()))
            save_json(args.out / "baseline.json", baseline)
            print(baseline, flush=True)

    step = len(history)
    if args.pause_after is not None and not step < args.pause_after < total:
        raise ValueError(f"pause-after must be between {step} and {total}, exclusive")
    evaluated = [r["dev"]["cer"] for r in history if "dev" in r]
    best = min(evaluated, default=math.inf)
    stale = len(evaluated) - 1 - evaluated.index(best) if evaluated else 0

    def snapshot(status):
        temp = checkpoint.with_suffix(".tmp")
        torch.save(dict(signature=signature, status=status, history=history,
                        weights={k: p.detach() for k, p in trainable.items()},
                        optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if amp else None), temp)
        temp.replace(checkpoint)
        report(args.out, history, status, total)

    with ExitStack() as stack:
        bar = stack.enter_context(tqdm(total=total, initial=step, unit="update", desc="Whisper LoRA"))
        writer = None
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            writer = stack.enter_context(SummaryWriter(str(args.out / "events"), purge_step=step+1))
        for epoch in range(step // per_epoch, args.epochs):
            model.train()
            ordered = train.copy()
            random.Random(args.seed + epoch).shuffle(ordered)
            for index in range(step % per_epoch, per_epoch):
                start = index * effective_batch
                group = ordered[start:start + effective_batch]
                lr = learning_rate(args, step, total)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                loss = 0.0
                for offset in range(0, len(group), args.batch_size):
                    batch = group[offset:offset+args.batch_size]
                    value = loss_for(batch) * (len(batch) / len(group))
                    scaler.scale(value).backward()
                    loss += value.detach().item()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
                if norm == 0 or not math.isfinite(loss):
                    raise RuntimeError("Invalid training loss or zero LoRA gradients")
                scaler.step(optimizer)
                scaler.update()
                step += 1
                peak = torch.cuda.max_memory_allocated()/2**20 if amp else 0
                record = dict(epoch=epoch+1, step=step, loss=loss, grad_norm=norm, lr=lr, peak_mib=peak)
                history.append(record)
                bar.set_postfix(epoch=epoch+1, loss=f"{loss:.4f}", lr=f"{lr:.2g}", MiB=int(peak), refresh=False)
                bar.update()
                if writer:
                    for key in ("loss", "grad_norm", "lr", "peak_mib"):
                        writer.add_scalar("train/" + key, record[key], step)
                epoch_end = step % per_epoch == 0
                if epoch_end and dev:
                    metrics, predictions = evaluate_dev(step)
                    print(metrics, flush=True)
                    record["dev"] = metrics
                    if writer:
                        writer.add_scalar("dev/cer", metrics["cer"], step)
                    if metrics["cer"] < best:
                        stale = 0
                        best = metrics["cer"]
                        model.save_pretrained(args.out / "adapter", save_embedding_layers=False)
                        atomic_text(args.out / "asr.jsonl", "".join(
                            json.dumps(p, ensure_ascii=False) + "\n" for p in predictions.values()))
                    else:
                        stale += 1
                elif epoch_end:
                    model.save_pretrained(args.out / "adapter", save_embedding_layers=False)
                status = "running"
                if step == total:
                    status = "completed"
                elif args.patience and stale >= args.patience:
                    status = "early_stopped"
                elif step == args.pause_after:
                    status = "paused"
                if epoch_end or step % args.save_every == 0 or status != "running":
                    snapshot(status)
                    if writer:
                        writer.flush()
                if status != "running":
                    print(f"{status}: {step}/{total} -> {args.out}")
                    return


def main():
    args = options()
    train, dev = prepare(args.manifest, args.smoke)
    print(f"train={len(train)}, dev={len(dev)}", flush=True)
    if not args.check_only:
        train_model(args, train, dev)


if __name__ == "__main__":
    main()
