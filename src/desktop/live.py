"""Microphone capture, format conversion and serial background decoding."""
from array import array
from collections import deque
from pathlib import Path
from threading import Condition
from time import monotonic
import tempfile
import wave

from PySide6.QtCore import QObject, QThread, Signal, QTimer
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSource

from ..asr.long_audio import RATE, trim_overlap
from ..asr.streaming import Stream
from ..pipeline import _join
from .service import Cancelled, Clip, make_recognizer


class PCMConverter:
    def __init__(self, fmt):
        import av
        self.rate = fmt.sampleRate()
        self.width = fmt.bytesPerFrame()
        self.layout = {1: "mono", 2: "stereo"}.get(fmt.channelCount())
        self.format = {QAudioFormat.Int16: "s16", QAudioFormat.Int32: "s32",
                       QAudioFormat.UInt8: "u8", QAudioFormat.Float: "flt"}.get(fmt.sampleFormat())
        if not self.format or not self.layout:
            raise ValueError("请将麦克风设为单声道或双声道后重试。")
        self.rest = b""
        self.converter = av.AudioResampler(format="s16", layout="mono", rate=RATE)

    def convert(self, data):
        import av
        frame = None
        if data is not None:
            data = self.rest + data
            n = len(data)//self.width
            self.rest = data[n*self.width:]
            if not n:
                return b""
            frame = av.AudioFrame(format=self.format, layout=self.layout, samples=n)
            frame.sample_rate = self.rate
            frame.planes[0].update(data[:n*self.width])
        return b"".join(bytes(f.planes[0])[:2*f.samples] for f in self.converter.resample(frame))


class Decoder(QThread):
    caption = Signal(str, bool, float, int)

    def __init__(self, runtime, key, threads):
        super().__init__()
        self.recognize = make_recognizer(runtime, key, threads, self.isInterruptionRequested)
        self.condition = Condition()
        self.queue = deque()
        self.ending = False
        self.segments = []
        self.error = ""
        self.first_ms = None
        self.started_at = None

    def submit(self, part):
        with self.condition:
            if self.ending:
                return
            if self.queue and not self.queue[-1].final:
                self.queue.pop()
            if len(self.queue) >= 40:
                raise ValueError("识别积压过多，已停止收音。请用轻量模型重新转写录音。")
            if part.final or not self.queue:
                self.queue.append(part)
                self.condition.notify()

    def end(self, cancel=False):
        with self.condition:
            self.ending = True
            if cancel:
                self.requestInterruption()
                self.queue.clear()
            self.condition.notify_all()

    def run(self):
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"live.wav"
                while True:
                    with self.condition:
                        self.condition.wait_for(lambda: self.queue or self.ending)
                        if not self.queue:
                            return
                        part = self.queue.popleft()
                    if self.isInterruptionRequested():
                        return
                    with wave.open(str(path), "wb") as out:
                        out.setparams((1, 2, RATE, 0, "NONE", ""))
                        out.writeframes(part.pcm)
                    text = _join(self.recognize(path))
                    elapsed = monotonic()-self.started_at
                    if self.segments and part.start*1000//RATE < self.segments[-1]["end_ms"]:
                        text = trim_overlap(self.segments[-1]["text"], text)
                    if text and self.first_ms is None:
                        self.first_ms = round(elapsed*1000)
                    if part.final and text:
                        self.segments.append(dict(start_ms=part.start*1000//RATE,
                                                  end_ms=part.end*1000//RATE, text=text))
                    self.caption.emit(text, part.final, max(0., elapsed-part.end/RATE), part.start)
        except Cancelled:
            pass
        except Exception as exc:
            self.error = f"实时识别失败（{type(exc).__name__}），可重新转写已录音频。"


class LiveSession(QObject):
    done = Signal()
    caption_error = Signal(str)
    tick = Signal(float)

    def __init__(self, runtime, key, threads, mode, path):
        super().__init__()
        self.path = path
        self.decoder = Decoder(runtime, key, threads)
        self.decoder.finished.connect(self._finished)
        self.decoder_done = False
        self.mode = mode
        self.stream = None
        self.caption_start = 0
        self.uncaptioned = False
        self.source = self.device = self.file = None
        self.stopped = self.cancelled = False
        self.error = ""
        self.levels = []
        self.samples = 0
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self.read)

    def set_captions(self, enabled):
        if self.stopped or enabled == (self.stream is not None):
            return
        if enabled:
            # New VAD state, but all timestamps stay relative to the same WAV.
            stream = Stream(self.decoder.submit, self.mode)
            self.caption_start = self.samples
            stream.samples = self.samples
            self.stream = stream
        else:
            stream, self.stream = self.stream, None
            stream.finish()

    def start(self, device=None, captions=True):
        self.set_captions(captions)
        # Tests supply PCM directly, without ever opening a physical microphone.
        if device is not None:
            fmt = QAudioFormat()
            fmt.setSampleRate(RATE)
            fmt.setChannelCount(1)
            fmt.setSampleFormat(QAudioFormat.Int16)
            if not device.isFormatSupported(fmt):
                fmt = device.preferredFormat()
            self.converter = PCMConverter(fmt)
            self.source = QAudioSource(device, fmt, self)
            self.source.setBufferSize(fmt.bytesForDuration(500000))
        self.file = wave.open(str(self.path), "wb")
        self.file.setparams((1, 2, RATE, 0, "NONE", ""))
        self.decoder.started_at = monotonic()
        self.decoder.start()
        if self.source:
            self.device = self.source.start()
            if not self.device:
                self.fail("无法启动麦克风，请检查系统录音权限。")
                return
            self.timer.start()

    def read(self):
        try:
            if (self.source.error() not in (QAudio.NoError, QAudio.UnderrunError)
                    or self.source.state() == QAudio.StoppedState):
                self.fail("麦克风连接中断，请检查设备。")
                return
            if not self.samples and monotonic()-self.decoder.started_at > 4:
                self.fail("没有收到麦克风数据，请检查录音权限。")
                return
            self.feed(self.converter.convert(bytes(self.device.readAll())))
        except Exception as exc:
            self.fail(str(exc) if isinstance(exc, ValueError) else "采集失败，请检查设备和磁盘空间。")

    def feed(self, pcm):
        if not pcm or self.stopped:
            return
        self.file.writeframesraw(pcm)
        self.samples += len(pcm)//2
        values = array("h", pcm)
        self.levels.append(max(abs(min(values)), abs(max(values))))
        if self.stream is None:
            self.uncaptioned = True
        else:
            self.stream.feed(pcm)
        self.tick.emit(self.samples/RATE)

    def fail(self, message):
        self.error = message
        self.stop()

    def stop(self, cancel=False):
        self.cancelled |= cancel
        if self.stopped:
            if cancel:
                self.decoder.end(True)
            return
        self.timer.stop()
        try:
            if self.source and self.device and not cancel and not self.error:
                self.feed(self.converter.convert(bytes(self.device.readAll())))
                self.feed(self.converter.convert(None))
            if self.stream is not None and not cancel and not self.error:
                self.stream.finish()
        except Exception as exc:
            self.error = f"录音收尾失败（{type(exc).__name__}）"
        finally:
            self.stopped = True
            if self.source:
                self.source.stop()
            try:
                if self.file:
                    self.file.close()
            except OSError:
                self.error = "无法保存录音，请检查磁盘空间。"
                self.cancelled = True
            self.decoder.end(self.cancelled or bool(self.error))
            if self.decoder_done:
                self.done.emit()

    def _finished(self):
        self.decoder_done = True
        if self.stopped:
            self.done.emit()
        else:
            # Capture and the WAV writer must outlive a failed recognizer.
            self.stream = None
            self.uncaptioned = True
            self.caption_error.emit(self.decoder.error or "识别意外停止")

    def clip(self, title):
        peak = max(self.levels, default=0) or 1
        return Clip(self.path, title, self.samples/RATE, [(x/peak)**0.6 for x in self.levels])
