"""Cross-check all four prediction sets and export local comparison tables."""
import csv
import json
from pathlib import Path

from ..dataset import read_rows
from .evaluate_test import DATA, FILES, alignment, digest, normalize, scores
from .experiment import save_json


def report(root):
    import numpy as np

    manifest = DATA / "test.jsonl"
    cfg = json.loads((root / "config.json").read_text())
    if cfg["manifest"] != digest(manifest):
        raise ValueError("Manifest changed")
    ref = read_rows(manifest, "manifest")
    summary = json.loads((root / "results.json").read_text())
    models = list(FILES)
    pred = {}
    for name in models:
        pred[name] = read_rows(root / f"{name}.jsonl", "predictions")
        row = summary[name]
        actual = scores(ref, pred[name])
        if (actual["model_version"] != name or actual["count"] != 5129 or
                any(row[k] != v for k, v in actual.items())):
            raise ValueError(name)
        row["invalid_utf8_files"] = len(list((root/name).glob("*.raw")))
        row["replacement_outputs"] = sum("\ufffd" in p["asr_text"] for p in pred[name].values())
        row["prediction_sha256"] = digest(root / f"{name}.jsonl")
    with (root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, list(summary[models[0]]))
        writer.writeheader()
        writer.writerows(summary.values())

    speakers = sorted({r["speaker"] for r in ref.values()})
    indices = {s: j for j, s in enumerate(speakers)}
    counts = np.zeros((len(speakers), 1+len(models)), dtype=np.int64)
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "speaker", "seconds", "reference", *models,
                         *[name + "_errors" for name in models]])
        for key, row in ref.items():
            text = normalize(row["text"])
            hypotheses = [pred[name][key]["asr_text"] for name in models]
            errors = [alignment(text, normalize(x))[0] for x in hypotheses]
            counts[indices[row["speaker"]]] += [len(text), *errors]
            # Keep spreadsheet viewers from interpreting transcripts as formulas.
            cells = [("'" + x if x.lstrip().startswith(("=", "+", "-", "@")) else x)
                     for x in [row["text"], *hypotheses]]
            writer.writerow([key, row["speaker"], row["duration"], *cells, *errors])
    if counts.sum(axis=0).tolist() != [52230, *[summary[m]["errors"] for m in models]]:
        raise ValueError("Speaker aggregation mismatch")
    rng = np.random.default_rng(73)
    draws = []
    for _ in range(100):
        sample = rng.integers(len(counts), size=(100, len(counts)))
        total = counts[sample].sum(axis=1)
        draws.append(total[:, 1:] / total[:, :1])
    cer = np.concatenate(draws)
    intervals = {}
    for i, j in [(1, 0), (2, 1), (3, 1), (3, 2)]:
        delta = 100 * (cer[:, i] - cer[:, j])
        intervals[f"{models[i]}-{models[j]}"] = np.percentile(delta, [2.5, 97.5]).tolist()
    save_json(root / "paired_cer_pp.json", intervals)
    print(intervals)
    print((root / "summary.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    report(Path("runs/cv21-test"))
