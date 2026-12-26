from collections.abc import Callable, Iterable
from pathlib import Path

MODES = ("cantonese", "chinese", "both")


def _join(parts):
    result = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if result:
            boundary = result[-1][-1] + part[0]
            if boundary.isascii() and boundary.isalnum():
                result.append(" ")
        result.append(part)
    return "".join(result)


class YueSense:
    def __init__(self, recognize: Callable[[Path], Iterable[str]],
                 rewrite: Callable[[str], str] | None = None):
        self.recognize = recognize
        self.rewrite = rewrite

    def transcribe(self, audio, mode="cantonese"):
        if mode not in MODES:
            raise ValueError(f"未知输出模式 {mode}")
        if mode != "cantonese" and self.rewrite is None:
            raise ValueError("请指定转换模型，或使用 cantonese 模式")
        segments = [s.strip() for s in self.recognize(Path(audio)) if s.strip()]
        result = {}
        if mode != "chinese":
            result["cantonese"] = _join(segments)
        if mode != "cantonese":
            result["chinese"] = _join(self.rewrite(s) for s in segments)
        return result
