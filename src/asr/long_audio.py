"""Bounded-memory WAV segmentation and segment-level transcription."""
from bisect import bisect_left
from pathlib import Path
import re
import tempfile
import wave

from ..pipeline import _join

RATE = 16000
FRAME = 480  # WebRTC supports 30 ms at 16 kHz.
MODES = {"balanced": 2, "strict": 3, "off": None}
LIMIT = RATE * 28
OVERLAP = RATE * 3 // 5


def regions(flags, length):
    """Discard isolated triggers, merge short pauses, retain context at both ends."""
    start = last = None
    hits = 0
    for i, active in enumerate(flags):
        if active:
            if start is None:
                start = i
            last = i
            hits += 1
        elif start is not None and i - last >= 22:
            if hits >= 4:
                yield max(0, start - 8)*FRAME, min(length, (last + 9)*FRAME)
            start = None
            hits = 0
    if start is not None and hits >= 4:
        yield max(0, start - 8)*FRAME, min(length, (last + 9)*FRAME)


def join_nearby(spans, length):
    """Keep short utterances in context and avoid decoding tiny tails alone."""
    pending = None
    first = True
    for start, end in spans:
        if pending:
            a, b = pending
            gap = start - b
            if gap <= RATE*0.6 and (length <= RATE*12 or min(b-a, end-start) < RATE*1.25):
                start = a
            else:
                yield pending
                first = False
        if first and start < RATE:
            start = 0
        pending = start, end
    if pending:
        yield start, length if length-end < RATE else end


def windows(spans, pauses=()):
    centers = [(a+b)//2 for a,b in pauses if b-a >= 8*FRAME]
    for start, end in spans:
        while end - start > LIMIT:
            # Avoid a tiny last window when speech barely exceeds the limit.
            cut = min(start + LIMIT, end - 2*RATE)
            # Split long monologues at a real break when possible. No text
            # deduplication is needed when both windows meet inside a pause.
            i = bisect_left(centers, cut+1)-1
            if i >= 0 and centers[i] >= start+14*RATE:
                cut = centers[i]
                yield start, cut
                start = cut
                continue
            yield start, cut
            start = cut - OVERLAP
        yield start, end


def context_windows(detected, quiet, length, speech):
    """Avoid joining a tail to the next utterance across sustained silence."""
    pending = None
    lead = None
    q = 0
    for a, b in detected:
        while q < len(quiet) and quiet[q][1] <= a:
            q += 1
        # Only the unpadded core counts as evidence of a voice. WebRTC can
        # keep firing into digital silence, particularly at an abrupt cut.
        if q < len(quiet):
            left, right = quiet[q]
            if left <= a+8*FRAME and b-8*FRAME <= right:
                # Keep a limited pre-roll for the next decoder call, but
                # never allocate any subtitle text to this silent trigger.
                lead = a,b
                continue
        if speech is not None:
            speech.append((a*1000//RATE,b*1000//RATE))
        if lead is not None and a-lead[1] <= RATE*.60 and a-lead[0] <= RATE*1.25:
            if pending:
                yield pending
            pending = lead[0],b
            lead = None
            continue
        lead = None
        if pending:
            start, end = pending
            gap = a-end
            across = any(left < a+8*FRAME and right > end-8*FRAME
                         for left,right in quiet[max(0,q-1):q+1])
            tail = min(end-start, b-a) < RATE*1.25
            if not across and b-start <= 18*RATE and (
                    gap <= RATE*.30 or (tail and gap <= RATE*.60)
                    or (b-a < RATE*.85 and gap <= RATE*1.5)):
                a = start
            else:
                yield pending
        elif a < RATE:
            a = 0
        pending = a,b
    if pending:
        a,b = pending
        yield a, length if length-b < RATE else b


def display_spans(spans, pauses):
    """Remove dead air from caption timing without trimming decoder context."""
    stops = [b for a,b in pauses]
    for start,end in spans:
        cursor = start
        for i in range(bisect_left(stops,start),len(pauses)):
            a,b = pauses[i]
            if a >= end:
                break
            if b-a < 15*FRAME:
                continue
            until = min(end,a+3*FRAME)
            if until-cursor >= 5*FRAME:
                yield cursor//16, until//16
            cursor = max(cursor,b-2*FRAME)
        if end-cursor >= 5*FRAME:
            yield cursor//16,end//16


def plan(source, mode, check, progress, speech=None):
    length = source.getnframes()
    if not length:
        return []
    if mode == "off":
        return list(windows([(0, length)]))
    try:
        import webrtcvad
    except ImportError as exc:
        raise ValueError("请安装 webrtcvad-wheels 或关闭语音检测。") from exc
    detector = webrtcvad.Vad(MODES[mode])
    use_quiet = mode == "balanced" and length > 12*RATE
    quiet = []
    pauses = []

    def flags():
        pct = -1
        silent = None
        inactive = None
        for pos in range(0, length, FRAME):
            if pos % (FRAME*32) == 0:
                check()
                current = pos * 10 // length
                if current != pct:
                    progress("正在检测语音", current)
                    pct = current
            pcm = source.readframes(FRAME)
            if len(pcm) != min(FRAME, length-pos)*2:
                raise ValueError("音频文件不完整，请重新导入。")
            if use_quiet:
                # Near-digital silence can still trigger the VAD hangover.
                if all(-32 <= x <= 32 for x in memoryview(pcm).cast("h")):
                    if silent is None:
                        silent = pos
                elif silent is not None:
                    if pos-silent >= 30*FRAME:
                        quiet.append((silent,pos))
                    silent = None
            active = detector.is_speech(pcm.ljust(FRAME*2, b"\0"), RATE)
            if use_quiet:
                if not active and inactive is None:
                    inactive = pos
                elif active and inactive is not None:
                    if pos-inactive >= 8*FRAME:
                        pauses.append((inactive,pos))
                    inactive = None
            yield active
        if inactive is not None and length-inactive >= 8*FRAME:
            pauses.append((inactive,length))
        if silent is not None and length-silent >= 30*FRAME:
            quiet.append((silent,length))

    detected = list(regions(flags(), length))
    if use_quiet:
        merged = []
        for a,b in sorted(pauses+quiet):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0],max(b,merged[-1][1]))
            else:
                merged.append((a,b))
        padded = []
        result = list(windows(context_windows(detected, quiet, length, padded),merged))
        if speech is not None:
            speech.extend(display_spans([(a*16,b*16) for a,b in padded],merged))
        return result
    if speech is not None:
        speech.extend((a*1000//RATE, b*1000//RATE) for a, b in detected)
    spans = list(join_nearby(detected, length))
    # Isolated short utterances lose context when clipped. Keep them intact
    # unless there is a substantial pause or the user requested strict VAD.
    if mode == "balanced" and spans and length <= 12*RATE:
        bounds = [(0, 0), *spans, (length, length)]
        if all(b[0]-a[1] < 2*RATE for a, b in zip(bounds, bounds[1:])):
            return [(0, length)]
    return list(windows(spans))


def trim_overlap(left, right):
    # A single matching character is common in Cantonese and may be intentional.
    for size in range(min(8, len(left), len(right)), 1, -1):
        if left.endswith(right[:size]):
            return right[size:].lstrip()
    return right


_LOOP = re.compile(r"([㐀-鿿]{1,12}?)\1{5,}")


def looping(text):
    """Flag extreme token cycles, not ordinary repeated replies or numbers."""
    compact = re.sub(r"[，。？！、,.!?；;：:\s]", "", text)
    return any(len(m[0]) >= 18 for m in _LOOP.finditer(compact))


def retry_split(pcm):
    """Find the quietest 210 ms near the middle, keeping both sides usable."""
    samples = memoryview(pcm).cast("h")
    middle = len(samples)//2
    def cost(pos):
        energy = sum(abs(x) for x in samples[pos-3*FRAME:pos+4*FRAME])
        return energy,abs(pos-middle)
    return min(range(len(samples)//3,2*len(samples)//3,FRAME),key=cost)


class Segmented:
    """Wrap a file recognizer. Resume only with a cache scoped to this clip and settings."""
    def __init__(self, recognize, mode="balanced", *, check=lambda: None,
                 progress=lambda *_: None, partial=lambda *_: None, cache=None, neural=None):
        if mode not in MODES:
            raise ValueError("未知语音检测模式")
        self.recognize = recognize
        self.mode = mode
        self.check = check
        self.progress = progress
        self.partial = partial
        self.cache = cache
        self.neural = neural if mode == "balanced" else None
        self.segments = []

    def __call__(self, audio):
        self.segments = []
        self.speech = []
        self.check()
        # CLI predict reuses one recognizer for many files of equal length.
        # Only the desktop explicitly supplies a resume cache.
        cache = self.cache if self.cache is not None else {}
        path_id = Path(audio).resolve()
        stat = path_id.stat()
        identity = (path_id, stat.st_size, stat.st_mtime_ns, self.mode)
        try:
            source = wave.open(str(audio), "rb")
        except (wave.Error, EOFError) as exc:
            raise ValueError("无法读取 PCM WAV") from exc
        with source, tempfile.TemporaryDirectory() as folder:
            if source.getparams()[:3] != (1, 2, RATE):
                raise ValueError("需要 16 kHz 单声道 PCM16 WAV")
            spans = (self.neural.plan(source,self.check,self.progress,self.speech) if self.neural
                     else plan(source, self.mode, self.check, self.progress, self.speech))
            path = Path(folder) / "part.wav"
            previous, previous_end = "", 0
            def decode(start,end):
                self.check()
                key = (identity, start, end)
                if key not in cache:
                    source.setpos(start)
                    pcm = source.readframes(end-start)
                    if len(pcm) != 2*(end-start):
                        raise ValueError("音频文件不完整，请重新导入。")
                    with wave.open(str(path), "wb") as out:
                        out.setparams((1, 2, RATE, 0, "NONE", ""))
                        out.writeframes(pcm)
                    cache[key] = _join(self.recognize(path))
                    score = getattr(self.recognize,"last_score",None)
                    if isinstance(score,tuple):
                        cache[(key,"score")] = score
                return cache[key]

            for index, (start, end) in enumerate(spans):
                pct = 10 + index*89//len(spans)
                self.progress(f"正在识别粤语  {index+1}/{len(spans)}",pct)
                raw = decode(start,end)
                parts = [(start,end,raw)]
                if self.mode == "balanced" and end-start >= 4*RATE and looping(raw):
                    self.check()
                    self.progress("检测到异常重复，正在分段复核",pct)
                    source.setpos(start)
                    cut = start + retry_split(source.readframes(end-start))
                    margin = RATE//8
                    retry = [(a,b,decode(a,b)) for a,b in
                             [(start,cut+margin),(cut-margin,end)]]
                    if all(t and not looping(t) for _,_,t in retry):
                        parts = retry
                    elif self.neural and end-start >= 6*RATE:
                        # Never silently delete repeated words. If the half-window
                        # retry also loops, try a final, differently bounded pass.
                        self.progress("正在复核重复话轮",pct)
                        third = (end-start)//3
                        limits = [start,start+third,end-third,end]
                        shorter = []
                        for x,y in zip(limits,limits[1:]):
                            x,y = max(start,x-margin),min(end,y+margin)
                            candidate = decode(x,y)
                            if not candidate or looping(candidate):
                                break
                            shorter.append((x,y,candidate))
                        if len(shorter)==3:
                            parts = shorter
                for a,b,raw in parts:
                    text = trim_overlap(previous,raw) if a < previous_end else raw
                    previous,previous_end = raw,b
                    if text:
                        self.segments.append(dict(start_ms=a*1000//RATE,
                                                  end_ms=b*1000//RATE,text=text))
                        score = cache.get(((identity,a,b),"score"))
                        if score:
                            self.segments[-1]["token_score"] = score
                        if self.neural:
                            self.check()
                            self.progress("粤语字幕强制对齐",pct)
                            self.segments[-1]["marks"] = self.neural.align(source,a,b,text)
                        self.partial(text)
        self.check()
        self.progress("转写完成", 100)
        return [s["text"] for s in self.segments]
