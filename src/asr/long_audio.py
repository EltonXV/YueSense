"""Bounded-memory WAV segmentation and segment-level transcription."""
from pathlib import Path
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


def windows(spans):
    for start, end in spans:
        while end - start > LIMIT:
            # Avoid a tiny last window when speech barely exceeds the limit.
            cut = min(start + LIMIT, end - 2*RATE)
            yield start, cut
            start = cut - OVERLAP
        yield start, end


def plan(source, mode, check, progress):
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

    def flags():
        pct = -1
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
            yield detector.is_speech(pcm.ljust(FRAME*2, b"\0"), RATE)

    spans = list(join_nearby(regions(flags(), length), length))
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


class Segmented:
    """Wrap a file recognizer. Resume only with a cache scoped to this clip and settings."""
    def __init__(self, recognize, mode="balanced", *, check=lambda: None,
                 progress=lambda *_: None, partial=lambda *_: None, cache=None):
        if mode not in MODES:
            raise ValueError("未知语音检测模式")
        self.recognize = recognize
        self.mode = mode
        self.check = check
        self.progress = progress
        self.partial = partial
        self.cache = cache
        self.segments = []

    def __call__(self, audio):
        self.segments = []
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
            spans = plan(source, self.mode, self.check, self.progress)
            path = Path(folder) / "part.wav"
            previous, previous_end = "", 0
            for index, (start, end) in enumerate(spans):
                self.check()
                self.progress(f"正在识别粤语  {index+1}/{len(spans)}", 10 + index*89//len(spans))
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
                raw = cache[key]
                text = trim_overlap(previous, raw) if start < previous_end else raw
                previous, previous_end = raw, end
                if text:
                    self.segments.append(dict(start_ms=start*1000//RATE,
                                              end_ms=end*1000//RATE, text=text))
                    self.partial(text)
        self.check()
        self.progress("转写完成", 100)
        return [s["text"] for s in self.segments]
