"""Local media conversion and transcription. No Qt event loop required."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from ..asr import WhisperCpp
from ..asr.long_audio import Segmented
from ..pipeline import YueSense

FORMATS = "wav mp3 m4a flac aac ogg opus wma mp4".split()
MODELS = {"q8_0": "Q8 · 均衡", "q5_0": "Q5 · 轻量"}


@dataclass(frozen=True)
class Runtime:
    root: Path

    @classmethod
    def discover(cls):
        if getattr(sys, "frozen", False):
            return cls(Path(sys._MEIPASS))
        for root in (Path(__file__).resolve().parents[2], Path.cwd()):
            if (root / "models/yuesense-cv21").is_dir():
                return cls(root)
        return cls(Path.cwd())

    @property
    def exe(self):
        return self.root / "build/whisper-v1.8.2/whisper-cli.exe"

    def model(self, key):
        return self.root / "models/yuesense-cv21" / (key + ".bin")

    def ready(self, key):
        return self.exe.is_file() and self.model(key).is_file()


@dataclass
class Clip:
    path: Path
    title: str
    duration: float
    levels: list


class Cancelled(Exception):
    pass


def convert(source, destination, progress, cancelled):
    import av
    from array import array

    if not source.is_file() or source.suffix.lower()[1:] not in FORMATS:
        raise ValueError("请选择本机的音频文件，例如 MP3、WAV 或 M4A。")
    levels = []
    written = 0
    last = -1
    try:
        with av.open(str(source), options={"protocol_whitelist": "file", "format_whitelist":
                     "wav,mp3,flac,aac,mov,mp4,m4a,3gp,3g2,mj2,ogg,asf"}) as media:
            if not media.streams.audio:
                raise ValueError("这个文件没有音轨，请换一个音频文件。")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            with wave.open(str(destination), "wb") as output:
                output.setparams((1, 2, 16000, 0, "NONE", ""))
                def append(frame):
                    nonlocal written
                    pcm = bytes(frame.planes[0])[:frame.samples*2]
                    output.writeframesraw(pcm)
                    written += frame.samples
                    samples = array("h", pcm)
                    if samples:
                        levels.append(max(abs(max(samples)), abs(min(samples))))
                for frame in media.decode(audio=0):
                    if cancelled():
                        raise Cancelled
                    for chunk in resampler.resample(frame):
                        append(chunk)
                    if media.duration and media.duration > 0:
                        pct = min(99, int(written / 16000 * av.time_base * 100 / media.duration))
                        if pct != last:
                            progress("正在导入音频", pct)
                            last = pct
                for chunk in resampler.resample(None):
                    append(chunk)
        if written < 1600:
            raise ValueError("音频不足 0.1 秒，请换一段更长的录音。")
        peak = max(levels) or 1
        return Clip(destination, source.name, written / 16000, [(v/peak)**0.6 for v in levels])
    except av.error.FFmpegError as exc:
        raise ValueError("无法解码，请确认文件能正常播放，或转换为 WAV 后重试。") from exc


def transcribe(runtime, key, threads, path, progress, cancelled, *,
               mode="balanced", cache=None, partial=lambda *_: None, wait=lambda: None):
    if not runtime.ready(key):
        raise ValueError("找不到模型或识别程序，请切换模型或检查安装文件。")

    def check():
        wait()
        if cancelled():
            raise Cancelled

    def run(command, folder):
        log = Path(folder) / "engine.log"
        with log.open("wb") as output:
            proc = subprocess.Popen(command, cwd=folder, stdout=subprocess.DEVNULL, stderr=output,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while proc.poll() is None:
                    if cancelled():
                        raise Cancelled
                    try:
                        proc.wait(0.1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        return subprocess.CompletedProcess(command, proc.returncode, stderr=log.read_text("utf-8", errors="replace"))

    recognizer = WhisperCpp(runtime.model(key), runtime.exe, threads=threads, runner=run)
    engine = Segmented(recognizer, mode, check=check, progress=progress, partial=partial, cache=cache)
    result = YueSense(engine).transcribe(path)
    if not result["cantonese"]:
        return None
    return dict(**result, original_segments=engine.segments, vad=mode)


def export_text(path, text, metadata):
    content = text
    if path.suffix.lower() == ".json":
        content = json.dumps({**metadata, "cantonese": text}, ensure_ascii=False, indent=2)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        temp.write_text(content, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
