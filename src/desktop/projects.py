"""Local, versioned JSON projects. No executable serialization or embedded media."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import shutil
import tempfile
from uuid import uuid4

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QFileDialog

from .caption_style import Style
from .service import FORMATS
from ..subtitles import Cue, validate

MAX_SIZE = 32 * 1024 * 1024


def backups():
    return Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)) / "字幕备份"


def write_atomic(path, data):
    if len(data)>MAX_SIZE:
        raise ValueError("工程文件过大，请先导出字幕。")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        except OSError:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_project(path):
    try:
        if path.stat().st_size>MAX_SIZE:
            raise ValueError("工程文件超过 32 MB")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data["format"]!="YueSense/1":
            raise ValueError("不支持的工程版本")
        duration = data["duration"]
        if type(duration)!=int or duration<1 or type(data["position"])!=int or not 0<=data["position"]<=duration:
            raise ValueError("工程时间无效")
        if type(data["names"])!=bool or not isinstance(data["transcript"],str):
            raise ValueError("工程文本无效")
        def decode(items):
            cues = tuple(Cue(**row) for row in items)
            if any(type(c.start)!=int or type(c.end)!=int or not isinstance(c.text,str)
                   or not isinstance(c.speaker,str) for c in cues):
                raise ValueError("工程字幕格式错误")
            validate(cues,duration)
            return cues
        data["cues"] = decode(data["cues"])
        data["style"] = Style(**data["style"])
        scores = {}
        for key,pair in data.get("scores",{}).items():
            i = int(key)
            if not (0<=i<len(data["cues"]) and len(pair)==2 and all(type(p) in (float,int) and 0<=p<=1 for p in pair)):
                raise ValueError("无效的片段分数")
            scores[data["cues"][i]]=tuple(pair)
        data["scores"]=scores
        history = []
        for index, rows in data["history"][-5:]:
            if type(index)!=int or not 0<=index<=len(rows):
                raise ValueError("无效的修改记录")
            history.append((decode(rows),index))
        data["past"] = history
        source = Path(data["source"])
        if not source.is_absolute() or source.drive.startswith("\\\\") or source.suffix[1:].lower() not in FORMATS:
            raise ValueError("工程须引用本地音视频文件")
        data["source"] = source
        if type(data["bytes"])!=int:
            raise ValueError("无效的源文件信息")
        return data
    except (KeyError,TypeError,AttributeError,RecursionError,UnicodeError,json.JSONDecodeError) as exc:
        raise ValueError("无法读取工程，请检查文件是否完整。") from exc


def save_project(studio, path):
    clip, model = studio.clip, studio.model
    source = clip.video or clip.source
    if source is None:
        raise ValueError("请先为录音保存工程。")
    history = []
    remaining = 20000
    for previous, index in reversed(model.past[-5:]):
        remaining -= len(previous)
        if remaining<0:
            break
        history.insert(0,(index,[asdict(c) for c in previous]))
    data = dict(format="YueSense/1", source=str(source.resolve()), bytes=source.stat().st_size,
                duration=model.duration, position=studio.ms, names=model.show_names,
                transcript=getattr(model,"transcript",""), history=history,
                scores={i:model.scores[c] for i,c in enumerate(model.cues) if c in model.scores},
                style=asdict(model.style), cues=[asdict(c) for c in model.cues])
    write_atomic(path,json.dumps(data,ensure_ascii=False,separators=(",",":")).encode("utf8"))


def save_as(studio):
    studio.player.pause()
    model, clip = studio.model, studio.clip
    name = getattr(model,"project_path", None) or Path(clip.title).stem+".yuesense"
    if not clip.video and not clip.source:
        from .view import confirm_action
        if not confirm_action(studio,"保存录音工程？","将同时在工程旁保存一份 WAV 录音，用于下次打开和回听。","继续","取消"):
            return
    dest,_ = QFileDialog.getSaveFileName(studio,"保存字幕工程",str(name),"YueSense 工程 (*.yuesense)")
    if not dest:
        return
    path = Path(dest)
    if path.suffix.lower()!=".yuesense":
        path = Path(dest+".yuesense")
        if path.exists():
            studio.warn("目标工程已存在，请重新选择文件名。")
            return
    try:
        if not clip.video and not clip.source:
            recording = path.with_name(path.stem+"-"+uuid4().hex[:8]+".wav")
            with recording.open("xb") as out:
                try:
                    with clip.path.open("rb") as source:
                        shutil.copyfileobj(source,out)
                except OSError:
                    out.close()
                    recording.unlink(missing_ok=True)
                    raise
            clip.source = recording
        save_project(studio,path)
    except (OSError,ValueError) as exc:
        studio.warn(str(exc) if isinstance(exc,ValueError) else "保存失败，请检查磁盘空间和文件权限。")
        return
    model.project_path = path
    editor = getattr(studio.parent(),"editor",None)
    if editor is not None and editor.toPlainText()==getattr(model,"transcript",""):
        editor.document().setModified(False)
    model.saved = model.cues
    model.saved_style = model.style
    model.saved_names = model.show_names
    studio.buttons()
    studio.note.setStyleSheet("color:#315781;")
    studio.note.setText("已保存工程 " + path.name + "，请保留原始媒体文件。")


def autosave(studio):
    if not (studio.clip.source or studio.clip.video):
        return
    model = studio.model
    try:
        if not hasattr(model,"backup_path"):
            root = backups()
            root.mkdir(parents=True, exist_ok=True)
            model.backup_path = root/(Path(studio.clip.title).stem[:70]+"-"+uuid4().hex[:8]+".yuesense")
        save_project(studio,model.backup_path)
        studio.auto_dirty = False
    except (OSError,ValueError):
        studio.warn("自动备份失败，请手动保存工程。")
