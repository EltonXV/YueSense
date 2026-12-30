"""Subtitle timing and interchange formats. All in-memory times are milliseconds."""
from dataclasses import dataclass, replace
from bisect import bisect_right
from html import escape
from math import ceil
import re

from .pipeline import _join


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str
    speaker: str = ""


def stamp(ms, separator="."):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{fraction:03}"


def parse_time(value):
    match = re.fullmatch(r"(?:(\d+):)?([0-5]?\d):([0-5]?\d)(?:[.,](\d{1,3}))?", value.strip())
    if not match:
        raise ValueError("时间请使用 00:01:23.450 或 01:23.450")
    h, m, s, f = match.groups()
    return ((int(h or 0)*60+int(m))*60+int(s))*1000 + int((f or "").ljust(3, "0"))


def validate(cues, duration):
    last = 0
    for i, c in enumerate(cues, 1):
        if not c.text.strip():
            raise ValueError(f"第 {i} 条字幕不能为空")
        if not 0 <= c.start < c.end <= duration:
            raise ValueError(f"第 {i} 条起止时间无效或超出媒体时长")
        if c.start < last:
            raise ValueError(f"第 {i} 条与上一条字幕重叠")
        last = c.end


def _cut(text, target, low, high):
    # Prefer sentence boundaries and avoid cutting short English words.
    def penalty(i):
        ch = text[i-1]
        cost = 0 if ch in "。？！?!；;" else 1 if ch in "，、,：: " else 4
        if i < len(text) and text[i] in "。，、？！?!；;,:：…）】」』”":
            cost += 10
        if ch in "（【「『“":
            cost += 10
        if i < len(text) and text[i] in "嘅咗啫喎啦㗎囉吖呀嘛":
            cost += 3
        if 0 < i < len(text) and (text[i-1:i+1] in
                ("我哋","你哋","佢哋","唔係","冇咗","今日","聽日","而家","香港","廣東","因為","所以")):
            cost += 5
        if i < len(text) and (ch+text[i]).isascii() and (ch+text[i]).isalnum():
            cost += 6
        return abs(i-target)+cost
    return min(range(low, high+1), key=penalty)


def divide(cue):
    text = cue.text.strip()
    span = cue.end-cue.start
    count = min(max(ceil(len(text)/20), ceil(span/6000)), max(1, span//800),
                max(1, len(text.strip())//2))
    # Reserve enough characters for the remaining cues. A punctuation bonus
    # must not collapse an adjacent caption to a one-frame flash.
    minimum = min(len(text)//count, max(2, ceil(800*len(text)/span)))
    pos = 0
    for i in range(1, count):
        target = round(i*len(text)/count)
        low = pos+minimum
        high = len(text)-(count-i)*minimum
        target = max(low, min(high, target))
        end = _cut(text, target, max(low, target-5), min(high, target+5))
        if text[pos:end].strip() and text[end:].strip():
            yield Cue(cue.start+span*pos//len(text), cue.start+span*end//len(text), text[pos:end].strip())
            pos = end
    yield Cue(cue.start+span*pos//len(text), cue.end, text[pos:].strip())


def align_speech(raw, speech):
    """Use pauses detected before short-clip context padding and window merging."""
    j = 0
    for cue in raw:
        while j < len(speech) and speech[j][1] <= cue.start:
            j += 1
        spans = []
        for k in range(j, len(speech)):
            a, b = speech[k]
            if a >= cue.end:
                break
            a, b = max(a, cue.start), min(b, cue.end)
            if b-a >= 150:
                if spans and a-spans[-1][1] < 250 and min(spans[-1][1]-spans[-1][0], b-a) < 900:
                    spans[-1] = (spans[-1][0], b)
                else:
                    spans.append((a,b))
        if not spans:
            yield cue
            continue
        # A brief reply should not stay on screen across a long pause.
        limit = sum(not ch.isspace() and ch not in "。，、？！?!；;,:：" for ch in cue.text)
        if len(spans) > max(1,limit):
            spans = sorted(sorted(spans,key=lambda p:p[1]-p[0],reverse=True)[:max(1,limit)])
        total = sum(b-a for a,b in spans)
        pos = elapsed = 0
        for i,(a,b) in enumerate(spans):
            elapsed += b-a
            target = round(len(cue.text)*elapsed/total)
            low, high = pos+1, len(cue.text)-(len(spans)-i-1)
            target = min(high,max(low,target))
            end = high if i == len(spans)-1 else _cut(cue.text,target,max(low,target-3),min(high,target+3))
            if cue.text[pos:end].strip():
                # Let short responses linger briefly, never across the next turn.
                ceiling = spans[i+1][0] if i+1 < len(spans) else cue.end
                until = min(ceiling,b+150,max(b,a+800))
                yield Cue(a,until,cue.text[pos:end].strip())
            pos = end


def anchored(cue,marks,speech):
    """Cut at CTC gaps and stable speaker changes. Keep original spelling."""
    from collections import Counter
    cuts = [0]
    for i in range(1,len(marks)):
        _,t,label = marks[i]
        _,prev,prior = marks[i-1]
        change = (prior!=label and label.startswith("S") and
                  (prior.startswith("S") or t-prev>=200) and
                  (t-prev>=240 or i+1<len(marks) and marks[i+1][2]==label))
        age = t-marks[cuts[-1]][1]
        between = cue.text[marks[i-1][0]:marks[i][0]]
        sentence = any(ch in "，。？！,?!" for ch in between)
        word = (cue.text[marks[i-1][0]]+cue.text[marks[i][0]])
        if word.isascii() and word.isalnum() and len(between)==1 and age<6000:
            continue
        if (t-prev>=720 or change or age>=5100 or
                (sentence and age>=1200 and (t-prev>=320 or age>=3000))
                or marks[i][0]-marks[cuts[-1]][0]>=20):
            cuts.append(i)
    cuts.append(len(marks))
    for i,j in zip(cuts,cuts[1:]):
        left = marks[i][0] if i else 0
        right = marks[j][0] if j<len(marks) else len(cue.text)
        t,u = marks[i][1],marks[j-1][1]
        extra = max(0,800-(u-t+400))
        a,b = max(cue.start,t-160-extra//2),min(cue.end,u+240+extra//2)
        if i:
            a = max(a,(marks[i-1][1]+t)//2)
        if j<len(marks):
            b = min(b,(u+marks[j][1])//2)
        for start,end in speech:
            if start>u:
                break
            if start<=t<end:
                a = max(a,start)
            if start<=u<end:
                b = min(b,end)
        names = Counter(name for _,_,name in marks[i:j] if name!="待定")
        label = names.most_common(1)[0][0] if names else "待定"
        if b<=a:
            raise ValueError("Alignment outside clip")
        yield Cue(a,b,cue.text[left:right].strip(),label)


def settle(cues,speech):
    """Close small intra-turn gaps only inside confirmed neural speech."""
    settled = []
    j = 0
    for cue in cues:
        if settled:
            previous = settled[-1]
            gap = cue.start-previous.end
            while j<len(speech) and speech[j][1] <= previous.end:
                j += 1
            if (0<gap<=420 and j<len(speech) and speech[j][0]<=previous.end and
                    cue.start<=speech[j][1]):
                joint = (cue.start+previous.end)//2
                previous = replace(previous,end=joint)
                settled[-1] = previous
                cue = replace(cue,start=joint)
            if (cue.start==previous.end and cue.speaker==previous.speaker and
                    cue.speaker.startswith("S") and len(previous.text)+len(cue.text)<=20 and
                    min(previous.end-previous.start,cue.end-cue.start)<800 and
                    cue.end-previous.start<=5800):
                settled[-1] = merge(previous,cue)
                continue
        settled.append(cue)
    return settled


def reading_target(text):
    """Milliseconds of reading time. Latin text takes less space per character."""
    units = sum(1 if not ch.isascii() else .5 for ch in text if ch.isalnum())
    return min(5800,max(800,round(360+165*units)))


def adaptive_duration(cues, duration, speech=(), quiet=()):
    """Extend automatic timings into free space, without moving shared cuts."""
    starts = [a for a,b in speech]
    stops = [b for a,b in quiet]
    result = []
    for i,c in enumerate(cues):
        span = c.end-c.start
        need = max(0,reading_target(c.text)-span)
        j = bisect_right(starts,c.end-1)-1
        active = max(0,speech[j][1]-c.end) if j>=0 else 0
        # If the final detected character ends early, keep up with the voice
        # even when the nominal reading time is already satisfied.
        tail = min(active,160)
        if not need and not tail:
            result.append(c)
            continue
        left = result[-1].end if result else 0
        right = cues[i+1].start if i+1<len(cues) else duration
        if i+1<len(cues):
            nxt = cues[i+1]
            # Reserve a little lead-in for a short reply, and keep a visible
            # break when a gap separates two distinct utterances.
            gap = right-c.end
            reserve = min(gap//3,80,max(0,800-(nxt.end-nxt.start)))
            right -= reserve + (80 if gap>=450 else 0)
        # One Silero frame may straddle the actual start/end of silence.
        k = bisect_right(stops,c.end)
        if k<len(quiet):
            right = min(right,max(c.end,quiet[k][0]-32))
        k = bisect_right(stops,c.start)
        if k:
            left = max(left,min(c.start,stops[k-1]+32))
        if k<len(quiet) and quiet[k][0]<=c.start:
            left = c.start
        # Allow a bounded reading tail around VAD edges. A long silent gap
        # must never become an invitation to fill the entire gap with text.
        grace = 240 if span<800 else 80
        if not c.speaker and j>=0:
            # The fallback timing path already grants brief responses a tail.
            grace = min(grace,max(0,speech[j][1]+150-c.end))
        extra = min(right-c.end, max(need,tail), min(480,active+grace))
        lead = min(c.start-left,80 if c.speaker else 0,max(0,need-extra))
        result.append(replace(c,start=c.start-lead,end=c.end+extra))
    validate(result,duration)
    return result


def generate(segments, duration, edited=None, speech=(), quiet=()):
    """Resolve ASR overlap at its midpoint. Retain gaps and any manual corrections."""
    raw = [Cue(max(0, s["start_ms"]), min(duration, s["end_ms"]), s["text"].strip())
           for s in segments if s["text"].strip()]
    if not raw:
        return []
    for i in range(1, len(raw)):
        a, b = raw[i-1:i+1]
        if a.end > b.start:
            joint = (a.end+b.start)//2
            raw[i-1] = replace(a, end=joint)
            raw[i] = replace(b, start=joint)
    validate(raw, duration)
    marks = [s.get("marks",[]) for s in segments if s["text"].strip()]
    if edited is not None and edited.strip() != _join(c.text for c in raw):
        marks = []
        text = " ".join(edited.splitlines()).strip()
        if not text:
            return []
        # When the user edits a flat transcript there is no word alignment.
        # Keep original time spans and apportion the corrected text by length.
        total = sum(len(c.text) for c in raw)
        pos = weight = 0
        remapped = []
        for c in raw:
            weight += len(c.text)
            end = round(weight*len(text)/total)
            if text[pos:end].strip():
                remapped.append(replace(c, text=text[pos:end].strip()))
            pos = end
        raw = remapped
    if any(marks):
        result = []
        for c,points in zip(raw,marks):
            if points:
                try:
                    parts = list(anchored(c,points,speech))
                    validate(parts,duration)
                    result.extend(parts)
                    continue
                except ValueError:
                    pass
            result.extend(part for block in align_speech([c],speech) for part in divide(block))
        result = settle(result,speech)
    else:
        result = [part for c in align_speech(raw, speech) for part in divide(c)]
    validate(result, duration)
    return adaptive_duration(result,duration,speech,quiet)


def split(cue, at):
    if len(cue.text) < 2 or cue.end-cue.start < 2:
        raise ValueError("字幕太短，无法拆分")
    if not cue.start < at < cue.end:
        at = (cue.start+cue.end)//2
    target = round(len(cue.text)*(at-cue.start)/(cue.end-cue.start))
    j = _cut(cue.text, target, max(1, target-2), min(len(cue.text)-1, target+2))
    return [replace(cue,end=at,text=cue.text[:j].strip()),replace(cue,start=at,text=cue.text[j:].strip())]


def merge(a, b):
    return Cue(a.start,b.end,_join((a.text,b.text)),a.speaker if a.speaker==b.speaker else "待定")


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Microsoft YaHei UI,56,&H00FFFFFF,&H000000FF,&H00161C24,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,60,60,60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def render(cues, kind, duration):
    if not cues:
        raise ValueError("请先生成或添加字幕")
    validate(cues, duration)
    if kind == "txt":
        return "".join(c.text.strip()+"\n" for c in cues)
    if kind == "ass":
        def timecode(ms):
            return f"{ms//3600000}:" + stamp(ms % 3600000)[3:-1]
        lines = [ASS_HEADER]
        for c in cues:
            if c.start//10 == c.end//10:
                raise ValueError("ASS 精度为 10 毫秒，请延长过短的字幕")
            text = c.text.translate(str.maketrans({"\\":"＼", "{":"｛", "}":"｝"}))
            text = r"\N".join(text.splitlines())
            lines.append(f"Dialogue: 0,{timecode(c.start)},{timecode(c.end)},Default,,0,0,0,,{text}\n")
        return "".join(lines)
    if kind not in ("srt", "vtt"):
        raise ValueError("不支持的字幕格式")
    vtt = kind == "vtt"
    blocks = ["WEBVTT\n\n"] if vtt else []
    sep = "." if vtt else ","
    for i, c in enumerate(cues, 1):
        text = "\n".join(line.strip() for line in c.text.splitlines() if line.strip())
        text = escape(text, quote=False)
        blocks.append(f"{i}\n{stamp(c.start, sep)} --> {stamp(c.end, sep)}\n{text}\n\n")
    return "".join(blocks)
