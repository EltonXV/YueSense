"""Local whisper.cpp backend for canonical WAV files."""
import json
from pathlib import Path
import subprocess
import tempfile
import wave


def segments_from_json(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("transcription"), list):
        raise ValueError("whisper.cpp 输出缺少 transcription")
    segments = []
    for item in payload["transcription"]:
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
    def __init__(self, model, executable="whisper-cli"):
        self.model = Path(model)
        self.executable = executable

    def __call__(self, audio):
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
            prefix = Path(folder) / "result"
            command = [str(self.executable), "-m", str(self.model.resolve()), "-f", str(audio),
                       "-l", "zh", "-oj", "-of", str(prefix)]
            result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                    encoding="utf-8", errors="replace")
            if result.returncode:
                raise RuntimeError(f"whisper-cli 失败 {result.stderr[-500:]}")
            payload = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8-sig"))
            return list(segments_from_json(payload))
