"""One-cue model comparison. All decoders receive exactly the same PCM samples."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QVBoxLayout
from ..pipeline import _join
from ..asr.confidence import score_hint
from .service import Cancelled, MODELS, make_recognizer
from .widgets import Button


def compare(path, cue, runtime, keys, threads, progress, cancelled):
    if cue.end-cue.start>30000:
        raise ValueError("单句超过 30 秒，请先拆分再识别。")
    results = []
    with TemporaryDirectory() as folder:
        audio = Path(folder)/"sentence.wav"
        with wave.open(str(path),"rb") as src:
            if src.getparams()[:3]!=(1,2,16000):
                raise ValueError("请重新导入音频。")
            src.setpos(min(src.getnframes(),cue.start*16))
            pcm = src.readframes((cue.end-cue.start)*16)
        if not pcm or not any(pcm):
            raise ValueError("这段音频为静音，请调整起止时间。")
        with wave.open(str(audio),"wb") as out:
            out.setparams((1,2,16000,0,"NONE",""))
            out.writeframes(pcm)
        for i,key in enumerate(keys):
            if cancelled():
                raise Cancelled
            progress("正在复听本句 · "+MODELS[key],i*100//len(keys))
            engine = make_recognizer(runtime,key,threads,cancelled)
            engine.with_scores = True
            try:
                text = _join(engine(audio))
                results.append((key,text,engine.last_score))
            except (RuntimeError,ValueError,OSError):
                results.append((key,"",None))
    if cancelled():
        raise Cancelled
    if not any(text for _,text,_ in results):
        raise ValueError("未获得候选，请检查模型文件或调整本句时间。")
    progress("识别完成",100)
    return results


class Candidates(QDialog):
    def __init__(self, studio, index, results):
        super().__init__(studio)
        self.setWindowTitle(f"第 {index+1} 句 · 识别对照")
        self.setMinimumWidth(520)
        self.setStyleSheet("QDialog{background:white} QLabel{color:#294569} QPlainTextEdit{background:#F1F5FA;color:#172941;border:0;border-radius:7px;padding:4px}")
        box = QVBoxLayout(self)
        box.setContentsMargins(20,20,20,20)
        box.setSpacing(9)
        self.model = studio.model
        self.index = index
        self.cue = self.model.cues[index]
        for key,text,score in [(None,self.cue.text,self.model.scores.get(self.cue)),*results]:
            box.addWidget(QLabel((MODELS[key] if key else "当前字幕")+"    "+score_hint(score)))
            line = QHBoxLayout()
            view = QPlainTextEdit(text or "未能识别本句")
            view.setReadOnly(True)
            view.setFixedHeight(64)
            line.addWidget(view)
            if key:
                btn = Button("采用","pen",lambda checked=False,t=text,s=score:self.adopt(t,s),"outline",34)
                btn.setEnabled(bool(text) and text!=self.cue.text)
                btn.setAutoDefault(False)
                line.addWidget(btn)
            box.addLayout(line)
        keep = Button("保留原文","close",self.reject,"flat")
        keep.setAutoDefault(False)
        box.addWidget(keep,0,Qt.AlignRight)

    def adopt(self, text, score):
        updated = replace(self.cue,text=text)
        if score:
            self.model.scores[updated]=score
        self.model.apply(self.index,1,[updated])
        self.accept()
