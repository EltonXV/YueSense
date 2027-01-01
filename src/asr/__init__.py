"""Local whisper.cpp backend for canonical WAV files."""
import json
from .confidence import token_scores
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave


def segments_from_json(payload, *, timestamps=True):
    if not isinstance(payload, dict) or not isinstance(payload.get("transcription"), list):
        raise ValueError("whisper.cpp 输出缺少 transcription")
    segments = []
    for item in payload["transcription"]:
        if not timestamps:
            # whisper-cli -nt can emit undefined offsets. Preserve decoder order.
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError("无法读取识别文本")
            if item["text"].strip():
                yield item["text"].strip()
            continue
        try:
            start, end = item["offsets"]["from"], item["offsets"]["to"]
            text = item["text"]
        except (KeyError, TypeError) as exc:
            raise ValueError("无法读取时间戳或识别文本") from exc
        if not isinstance(text, str) or not all(type(t) is int for t in (start, end)) or not 0 <= start <= end:
            raise ValueError("识别片段格式无效")
        segments.append((start, end, text.strip()))
    previous = None
    for segment in sorted(segments, key=lambda s: s[0]):
        if segment != previous and segment[2]:
            yield segment[2]
        previous = segment


class WhisperCpp:
    def __init__(self, model, executable="whisper-cli", *, threads=6, runner=None):
        self.model = Path(model)
        self.executable = executable
        self.threads = threads
        self.runner = runner
        self.with_scores = False
        self.last_score = None

    def __call__(self, audio):
        self.last_score = None
        audio = Path(audio).resolve()
        if not self.model.is_file():
            raise FileNotFoundError(f"缺少 whisper.cpp 权重 {self.model}")
        try:
            with wave.open(str(audio), "rb") as stream:
                if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 16000, 2):
                    raise ValueError("需要 16 kHz 单声道 PCM16 WAV")
                if not stream.getnframes():
                    return []
                # Avoid hallucinations on completely zero-filled PCM.
                while chunk := stream.readframes(16000):
                    if chunk.count(0) != len(chunk):
                        break
                else:
                    return []
        except (wave.Error, EOFError) as exc:
            raise ValueError("无法读取 PCM WAV") from exc

        with tempfile.TemporaryDirectory() as folder:
            def native_path(path, short_name):
                # The Windows CLI reads argv through a narrow character API.
                if os.name != "nt" or str(path).isascii():
                    return str(path)
                staged = Path(folder) / short_name
                try:
                    staged.hardlink_to(path)
                except OSError:
                    shutil.copyfile(path, staged)
                return short_name

            prefix = Path(folder) / "result"
            exe = shutil.which(str(self.executable)) or str(self.executable)
            if Path(exe).is_file():
                exe = str(Path(exe).resolve())
            command = [exe, "-m", native_path(self.model.resolve(), "model.bin"),
                       "-f", native_path(audio, "input.wav"),
                       "-l", "zh", "-ojf" if self.with_scores else "-oj", "-nt", "-ng", "-t", str(self.threads), "-bs", "1",
                       "-bo", "1", "-nf", "-of", "result"]
            if self.runner:
                result = self.runner(command, folder)
            else:
                result = subprocess.run(command, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                        encoding="utf-8", errors="replace")
            if result.returncode:
                raise RuntimeError(f"whisper-cli 失败 {result.stderr[-500:]}")
            if not prefix.with_suffix(".json").exists():
                raise RuntimeError(f"whisper-cli 未生成转写文件 {result.stderr[-500:]}")
            payload = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8-sig", errors="replace"))
            if self.with_scores:
                self.last_score = token_scores(payload)
            return list(segments_from_json(payload, timestamps=False))
