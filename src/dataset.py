"""YueSense v1 JSONL readers and split-safe joins."""
import json
import math
from pathlib import Path

SPLITS = ("train", "dev", "test")


def read_rows(path, kind):
    required = {
        "manifest": ("split", "audio", "speaker", "session"),
        "targets": (),
        "predictions": ("model_version",),
    }[kind]
    text_field = {"manifest": "text", "targets": "chinese", "predictions": "asr_text"}[kind]
    records = {}
    groups = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            location = f"{path}:{number}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{location} JSON 无效") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location} 需要 JSON 对象")
            for field in ("id", *required):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{location} 缺少有效的 {field}")
            if not isinstance(row.get(text_field), str):
                raise ValueError(f"{location} {text_field} 必须是字符串")
            key = row["id"]
            if key in records:
                raise ValueError(f"{location} 重复 ID {key}")
            if kind == "manifest":
                split, duration = row["split"], row.get("duration")
                if split not in SPLITS:
                    raise ValueError(f"{location} split 无效")
                if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"{location} duration 无效")
                for field in ("speaker", "session", "audio"):
                    group = (field, row[field].strip())
                    if groups.setdefault(group, split) != split:
                        raise ValueError(f"{location} {field} 跨集合 {group[1]}")
            if kind == "targets" and type(row.get("reviewed")) is not bool:
                raise ValueError(f"{location} reviewed 需要布尔值")
            records[key] = row
    if kind == "manifest" and not records:
        raise ValueError("清单为空")
    return records


def join_targets(manifest, path):
    targets = read_rows(path, "targets")
    extras = targets.keys() - manifest.keys()
    if extras:
        raise ValueError(f"目标缺少对应原文 {sorted(extras)[:5]}")
    for key, target in targets.items():
        if target["reviewed"] and bool(manifest[key]["text"].strip()) != bool(target["chinese"].strip()):
            raise ValueError(f"{key} 已审核句对仅一侧为空")
    return targets


def training_pairs(manifest, targets):
    for key, row in manifest.items():
        target = targets.get(key)
        if row["split"] == "train" and row["text"].strip() and target and target["reviewed"]:
            yield {"id": key, "text": row["text"], "chinese": target["chinese"]}


def select_split(manifest, split):
    subset = {k: r for k, r in manifest.items() if r["split"] == split}
    if not subset:
        raise ValueError(f"{split} 集为空")
    return subset
