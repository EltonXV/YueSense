"""Decoder token summaries. These are not calibrated character accuracy estimates."""


def token_scores(payload):
    values = []
    for segment in payload.get("transcription", []):
        for token in segment.get("tokens", []):
            text = token.get("text","")
            p = token.get("p")
            if (text.strip() and not text.startswith("<|") and not text.startswith("[_")
                    and type(p) in (int,float) and 0 <= p <= 1):
                values.append(p)
    if values:
        return (sum(values)/len(values),min(values))


def needs_review(score):
    return score is not None and (score[0] < .75 or score[1] < .45)


def score_hint(score):
    if score is None:
        return "无词元分数"
    return f"识别片段词元均值 {score[0]:.0%}，最低 {score[1]:.0%}。仅供复核，不代表正确率。"


def cue_scores(cues, segments):
    """Propagate original window scores to overlapping cues, never to edited replacements."""
    result = {}
    first = 0
    for cue in cues:
        while first<len(segments) and segments[first]["end_ms"]<=cue.start:
            first += 1
        index = first
        while index<len(segments) and segments[index]["start_ms"]<cue.end:
            segment = segments[index]
            score = segment.get("token_score")
            if score and segment["end_ms"]>cue.start:
                old = result.get(cue,score)
                result[cue] = (min(old[0],score[0]),min(old[1],score[1]))
            index += 1
    return result
