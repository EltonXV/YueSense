import unicodedata


def normalize(text):
    normalized = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in normalized if not c.isspace() and not unicodedata.category(c).startswith("P"))


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def evaluate(references, predictions):
    if references.keys() != predictions.keys():
        missing = sorted(references.keys() - predictions.keys())[:5]
        extra = sorted(predictions.keys() - references.keys())[:5]
        raise ValueError(f"预测 ID 不匹配，缺失 {missing}，多余 {extra}")
    versions = {p["model_version"] for p in predictions.values()}
    if len(versions) != 1:
        raise ValueError("需要同一模型版本的预测")
    errors = chars = silence_errors = 0
    for key, row in references.items():
        ref = normalize(row["text"])
        hyp = normalize(predictions[key]["asr_text"])
        errors += distance(ref, hyp)
        chars += len(ref)
        silence_errors += int(not ref and bool(hyp))
    return {"count": len(references), "model_version": versions.pop(),
            "characters": chars, "errors": errors, "cer": errors / chars if chars else None,
            "silence_false_positives": silence_errors}
