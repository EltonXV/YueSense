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

FORMATS = "wav mp3 m4a flac aac ogg opus wma mp4 mov mkv webm m4v avi".split()
RECOMMENDED_MODEL = "v1"
VERSIONS = {"v1": "V1 Q8 · 日常推荐", "v3": "V3 Q8 · 多人对话", "v4": "V4 Q8 · 广州口语实验"}
MODELS = {**VERSIONS, "q8_0": "Q8 · 原版", "q5_0": "Q5 · 轻量"}


@dataclass(frozen=True)
class Runtime:
    root: Path

    @classmethod
    def discover(cls):
        if getattr(sys, "frozen", False):
            return cls(Path(sys._MEIPASS))
        for root in (Path(__file__).resolve().parents[2], Path.cwd()):
            if (root / "models/yuesense-cv21").is_dir() or (root / "models/yuesense-subtitle-v1").is_dir():
                return cls(root)
        return cls(Path.cwd())

    @property
    def exe(self):
        return self.root / "build/whisper-v1.8.2/whisper-cli.exe"

    def model(self, key):
        if key in VERSIONS:
            return self.root / "models" / ("yuesense-subtitle-" + key) / "q8_0.bin"
        return self.root / "models/yuesense-cv21" / (key + ".bin")

    def select_model(self, saved):
        # Experiment directories are deliberately outside the desktop allowlist.
        for key in (saved, RECOMMENDED_MODEL, *MODELS):
            if key in MODELS and self.ready(key):
                return key
        return RECOMMENDED_MODEL

    def ready(self, key):
        return self.exe.is_file() and self.model(key).is_file()


@dataclass
class Clip:
    path: Path
    title: str
    duration: float
    levels: list
    video: Path | None = None
    source: Path | None = None


class Cancelled(Exception):
    pass


def convert(source, destination, progress, cancelled):
    import av
    from array import array

    if not source.is_file() or source.suffix.lower()[1:] not in FORMATS:
        raise ValueError("请选择本机的音视频文件，例如 MP4、MP3 或 WAV。")
    levels = []
    written = 0
    last = -1
    try:
        with av.open(str(source), options={"protocol_whitelist": "file", "format_whitelist":
                     "wav,mp3,flac,aac,mov,mp4,m4a,3gp,3g2,mj2,ogg,asf,matroska,webm,avi"}) as media:
            if not media.streams.audio:
                raise ValueError("这个文件没有音轨，请换一个音频文件。")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            video = source.resolve() if media.streams.video and source.suffix.lower() in {
                ".mp4",".mov",".mkv",".webm",".m4v",".avi"} else None
            origin = (media.start_time or 0) / av.time_base
            media_samples = round(media.duration*16000/av.time_base) if video and media.duration else 0
            with wave.open(str(destination), "wb") as output:
                output.setparams((1, 2, 16000, 0, "NONE", ""))
                def silence(count):
                    nonlocal written
                    while count > 0:
                        if cancelled():
                            raise Cancelled
                        size = min(count, 1024)
                        output.writeframesraw(bytes(size*2))
                        written += size
                        count -= size
                        levels.append(0)

                def append(frame):
                    nonlocal written
                    pcm = bytes(frame.planes[0])[:frame.samples*2]
                    if video and frame.pts is not None and frame.time_base:
                        offset = round((float(frame.pts*frame.time_base)-origin)*16000)-written
                        if abs(offset) > 16000*3600*12:
                            raise ValueError("视频音轨时间异常，请检查源文件。")
                        if offset > 32:
                            silence(offset)
                        elif offset < -32:
                            pcm = pcm[-offset*2:]
                    if not pcm:
                        return
                    output.writeframesraw(pcm)
                    written += len(pcm)//2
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
                if written and written < media_samples <= 16000*3600*12:
                    silence(media_samples-written)
        if written < 1600:
            raise ValueError("音频不足 0.1 秒，请换一段更长的录音。")
        peak = max(levels) or 1
        return Clip(destination, source.name, written / 16000, [(v/peak)**0.6 for v in levels], video, source.resolve())
    except av.error.FFmpegError as exc:
        raise ValueError("无法解码，请确认文件能正常播放，或转换为 WAV 后重试。") from exc


def transcribe(runtime, key, threads, path, progress, cancelled, *,
               mode="balanced", cache=None, partial=lambda *_: None, wait=lambda: None,
               use_neural=True):
    if not runtime.ready(key):
        raise ValueError("找不到模型或识别程序，请切换模型或检查安装文件。")

    def check():
        wait()
        if cancelled():
            raise Cancelled

    recognizer = make_recognizer(runtime, key, threads, cancelled)
    if isinstance(recognizer, WhisperCpp):
        recognizer.with_scores = True
    neural = None
    folder = runtime.root/"models/scene-tools" if hasattr(runtime,"root") else None
    if use_neural and mode=="balanced" and key!="q5_0" and folder and (folder/"ctc.onnx").is_file():
        from ..asr.neural import Neural
        neural = Neural(folder)
    engine = Segmented(recognizer, mode, check=check, progress=progress, partial=partial,
                       cache=cache, neural=neural)
    result = YueSense(engine).transcribe(path)
    if not result["cantonese"]:
        return None
    return dict(**result, original_segments=engine.segments, speech_ms=engine.speech, vad=mode,
                quiet_ms=neural.quiet if neural else [],
                speaker_turns=neural.turns if neural else [], aligned=neural.aligned if neural else 0)


def make_recognizer(runtime, key, threads, cancelled):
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

    return WhisperCpp(runtime.model(key), runtime.exe, threads=threads, runner=run)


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
