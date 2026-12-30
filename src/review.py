"""Export a single manually verified span, without copying the full recording."""
import hashlib
import json
from pathlib import Path
import wave
from zipfile import ZipFile
from io import BytesIO
import os
import tempfile


def save_review(path, cue, folder):
    duration = cue.end - cue.start
    if cue.start < 0 or not 500 <= duration <= 30000 or not cue.text.strip():
        raise ValueError("请选择有文字、时长为 0.5 至 30 秒的字幕。")
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(),source.getsampwidth(),source.getframerate()) != (1,2,16000):
            raise ValueError("请重新导入媒体后再保存样本。")
        source.setpos(cue.start*16)
        pcm = source.readframes(duration*16)
        if len(pcm) < duration*32-16 or not any(pcm):
            raise ValueError("音频为空或超出范围，请检查起止时间。")
    uid = "review-" + hashlib.sha256(pcm).hexdigest()
    row = dict(id=uid, audio=uid+".wav", text=cue.text.strip(), text_raw=cue.text.strip(),
               duration=len(pcm)/32000, reviewed=True, start_ms=cue.start, end_ms=cue.end,
               source="manual", split=None, speaker=None, session=None)
    wav = BytesIO()
    with wave.open(wav,"wb") as out:
        out.setparams((1,2,16000,0,"NONE",""))
        out.writeframes(pcm)
    dest = Path(folder)/(uid[:23]+".zip")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        archive = Path(tmp)/"sample.zip"
        with ZipFile(archive,"w") as z:
            z.writestr(row["audio"],wav.getvalue())
            z.writestr("review.json",json.dumps(row,ensure_ascii=False,indent=2))
        try:
            if os.name == "nt":
                archive.rename(dest)
            else:
                os.link(archive,dest)
        except FileExistsError as exc:
            raise ValueError("该音频片段已保存，请选择其他文件夹保存修订版。") from exc
    return dest
