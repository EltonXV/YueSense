"""Character-level diagnostics on aligned manifest and prediction rows."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json

from .metrics import evaluate, normalize


def edits(ref, hyp):
    """Trace minimum-cost edits, preferring diagonal, deletion, then insertion."""
    prev = list(range(len(hyp)+1))
    trace = []
    for i, a in enumerate(ref, 1):
        row = [i]
        steps = bytearray()
        for j, b in enumerate(hyp, 1):
            costs = (prev[j-1] + (a != b), prev[j]+1, row[-1]+1)
            row.append(min(costs))
            steps.append(costs.index(row[-1]))
        trace.append(steps)
        prev = row
    i, j = len(ref), len(hyp)
    while i or j:
        step = 2 if not i else 1 if not j else trace[i-1][j-1]
        if step == 1:
            i -= 1
            yield "deletion", ref[i], ""
        elif step == 2:
            j -= 1
            yield "insertion", "", hyp[j]
        else:
            i -= 1
            j -= 1
            if ref[i] != hyp[j]:
                yield "substitution", ref[i], hyp[j]


def classifier():
    try:
        from opencc import OpenCC
        from ToJyutping import get_jyutping_candidates
    except ImportError as exc:
        raise ValueError("请安装 requirements-asr.txt 中的 OpenCC 与 ToJyutping。") from exc

    simplify = OpenCC("t2s").convert

    @lru_cache(maxsize=8192)
    def readings(char):
        return {p for _, options in get_jyutping_candidates(char) for p in (options or [])
                if p and p[-1].isdigit()}

    def classify(a, b):
        if simplify(a) == simplify(b):
            return "script"
        if readings(a) & readings(b):
            return "possible_homophone"
        return "other"
    return classify


def write_csv(path, columns, rows):
    def safe(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(map(safe, row))


def analyze(ref, pred, out, *, partial=False, linguistic=True):
    total = len(ref)
    if partial:
        if not pred or not pred.keys() <= ref.keys():
            raise ValueError("预测为空或包含所选集合以外的 ID")
        ref = {key: ref[key] for key in pred}
    summary = evaluate(ref, pred)
    classify = classifier() if linguistic else lambda *_: "unclassified"
    groups = defaultdict(Counter)
    confusions = Counter()
    totals = Counter()
    categories = Counter()
    wrong = Counter()
    frequency = Counter()
    rows = []
    for key, item in ref.items():
        a = normalize(item["text"])
        b = normalize(pred[key]["asr_text"])
        frequency.update(a)
        counts = Counter()
        for kind, x, y in edits(a, b):
            tag = classify(x, y) if kind == "substitution" else ""
            if tag:
                categories[tag] += 1
            if x:
                wrong[x] += 1
            confusions[kind, x, y, tag] += 1
            counts[kind] += 1
        totals.update(counts)
        errors = sum(counts.values())
        d = item["duration"]
        bucket = "<3s" if d < 3 else "3-6s" if d < 6 else "6-10s" if d < 10 else ">=10s"
        for group in [("duration", bucket), ("speaker", item["speaker"])]:
            groups[group].update(clips=1, characters=len(a), errors=errors)
        rows.append([key, d, errors, len(a), counts["substitution"], counts["deletion"],
                     counts["insertion"], item["text"], pred[key]["asr_text"]])
    if sum(totals.values()) != summary["errors"]:
        raise ValueError("错误对齐与 CER 不一致")
    summary.update(available=total, exact=sum(r[2] == 0 for r in rows),
                   edits=dict(totals), substitutions=dict(categories))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"clips.csv", ["id","seconds","errors","characters","S","D","I","reference","prediction"],
              sorted(rows, key=lambda r: -r[2]))
    write_csv(out/"confusions.csv", ["type","reference","prediction","category","count"],
              ((*key, n) for key, n in confusions.most_common()))
    write_csv(out/"characters.csv", ["reference","errors","occurrences","error_rate"],
              ((x, n, frequency[x], n/frequency[x]) for x, n in wrong.most_common()))
    write_csv(out/"groups.csv", ["group","value","clips","characters","errors","cer"],
              ((*key, g["clips"], g["characters"], g["errors"],
                g["errors"]/g["characters"] if g["characters"] else "")
               for key, g in sorted(groups.items())))
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
