"""V5.1 training-only edits. Preserve V5 development references byte-for-byte."""
from collections import Counter
from pathlib import Path
import json
import random
import re

from ..dataset import read_rows
from .experiment import save_json

ROOT = Path("data")


def clean(text):
    # Only explicit colloquial copula contexts. Do not rewrite nouns like 系統.
    return re.sub(r"(?<![聯系關])(?:[系繫](?=咪|唔|啊|呀|啦|咩|乜|咁|我|你|佢)|(?<=[唔真但都仲就即又])[系繫](?!統|列|所|數|名|主任))", "係", text)


def prepare():
    base = read_rows(ROOT/"mix-v5.jsonl", "manifest")
    gz = {k:r for k,r in read_rows(ROOT/"gz-v4.jsonl","manifest").items()
          if k.startswith("gz-") and r["split"]=="train"}
    cv = read_rows(ROOT/"subtitle-replay.jsonl","manifest")
    changed = {k:clean(r["text"]) for k,r in gz.items() if clean(r["text"])!=r["text"]}
    candidates = [k for k,r in base.items() if r["split"]=="train" and r["source"]=="GZ+CV21"]
    replace = set(random.Random(505).sample(candidates,928))
    for arm in ("clean","reduced"):
        path = ROOT/f"v51-{arm}.jsonl"
        rows = []
        counts = Counter()
        for k,r in base.items():
            if r["split"]=="train":
                if arm=="reduced" and k in replace:
                    r = gz[next(x for x in r["parents"] if x in gz)]
                ids = r.get("parents",[r["id"]])
                counts.update(x for x in ids if x in gz)
                if any(x in changed for x in ids):
                    words = [changed.get(x, (gz[x] if x in gz else cv[x])["text"]) for x in ids]
                    r = dict(r,text=" ".join(words))
            rows.append(r)
        if counts != Counter({k:1 for k in gz}):
            raise ValueError("Guangzhou training coverage changed")
        if [r for r in rows if r["split"]=="dev"] != [r for r in base.values() if r["split"]=="dev"]:
            raise ValueError("Dev references changed")
        with path.open("x",encoding="utf8") as f:
            for r in rows:
                print(json.dumps(r,ensure_ascii=False),file=f)
        read_rows(path,"manifest")
        print(arm,len(changed),sum("parents" in r and r["split"]=="train" for r in rows),flush=True)
    save_json(ROOT/"v51-edits.json", {k:[gz[k]["text"],v] for k,v in changed.items()})


if __name__ == "__main__":
    prepare()
