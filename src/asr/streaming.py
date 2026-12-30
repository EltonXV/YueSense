"""Online speech boundaries for little-endian 16 kHz mono PCM16."""
from collections import deque
from dataclasses import dataclass

from .long_audio import FRAME, RATE, MODES


@dataclass(frozen=True)
class Window:
    start: int
    pcm: bytes
    final: bool

    @property
    def end(self):
        return self.start + len(self.pcm)//2


class Stream:
    """Append-only utterances, with replaceable previews and forced-cut overlap."""
    def __init__(self, emit, mode="balanced", detector=None):
        self.emit = emit
        if detector is None and mode != "off":
            import webrtcvad
            vad = webrtcvad.Vad(MODES[mode])
            detector = lambda frame: vad.is_speech(frame, RATE)
        self.detect = detector
        self.prefix = deque(maxlen=9)
        self.pending = bytearray()
        self.active = bytearray()
        self.samples = self.hits = self.quiet = self.last_preview = 0
        self.closed = False

    def feed(self, pcm):
        if self.closed:
            raise ValueError("实时识别已结束")
        self.pending.extend(pcm)
        size = FRAME*2
        consumed = len(self.pending)//size*size
        for pos in range(0, consumed, size):
            self._frame(bytes(self.pending[pos:pos+size]))
        del self.pending[:consumed]

    def _frame(self, frame):
        self.samples += len(frame)//2
        voice = self.detect(frame.ljust(FRAME*2, b"\0")) if self.detect else any(frame)
        if not self.active:
            if not voice:
                self.prefix.append(frame)
                return
            self.active.extend(b"".join(self.prefix))
            self.prefix.clear()
            self.last_preview = self.samples - len(frame)//2
        self.active.extend(frame)
        self.hits += int(voice)
        self.quiet = 0 if voice else self.quiet+1
        if self.quiet >= 17 or len(self.active) >= RATE*2*12:
            self._commit(self.quiet < 17)
        elif self.hits >= 4 and self.samples-self.last_preview >= RATE*0.72:
            self._publish(False)
            self.last_preview = self.samples

    def _publish(self, final):
        self.emit(Window(self.samples-len(self.active)//2, bytes(self.active), final))

    def _commit(self, overlap=False):
        if self.hits >= 4:
            self._publish(True)
        self.prefix.clear()
        if overlap and self.hits >= 4:
            self.prefix.append(bytes(self.active[-RATE:]))  # 500 ms of PCM16
        self.active.clear()
        self.hits = self.quiet = 0

    def finish(self):
        if self.closed:
            return
        self.closed = True
        if len(self.pending)%2:
            raise ValueError("PCM 输入缺少半个采样")
        if self.pending:
            self._frame(bytes(self.pending))
        self._commit()
