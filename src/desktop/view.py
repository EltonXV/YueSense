from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFrame, QPlainTextEdit,
                               QDialog, QComboBox, QSpinBox, QFormLayout, QProgressBar, QSizePolicy)
from PySide6.QtMultimedia import QMediaDevices
from .service import MODELS
from .widgets import AudioPanel, Button, Wave, mark, label


STYLE = """
QWidget { color:#1B3347; font-family:"Microsoft YaHei UI"; font-size:14px; }
QMainWindow, QWidget#base { background:#F4F7FA; }
QDialog, QFrame#top { background:white; }
QFrame#top { border-bottom:1px solid #DFE7ED; }
QFrame#paper { border:1px solid #DEE6ED; background:white; border-radius:16px; }
QPlainTextEdit { color:#1D3849; font-size:17px; border:none; padding:8px; background:white; selection-background-color:#BFEBE5; selection-color:#122E36; }
QComboBox, QSpinBox {border:1px solid #CFDCE3; border-radius:7px; padding:7px; background:white;}
QComboBox:focus, QSpinBox:focus {border-color:#07867E;}
QComboBox QAbstractItemView {selection-background-color:#D9F1EE; selection-color:#095A55; background:white;}
QToolTip { color:white; background:#213B4A; border:0; padding:5px; }
QProgressBar {background:#E1EFEF;border:none;border-radius:3px;}
QProgressBar::chunk {background:#12978D;border-radius:3px;}
"""
MUTED = "color:#607788;font-size:13px;"
TITLE = "font-weight:600;font-size:17px;"


def row(layout, spacing=10):
    line = QHBoxLayout()
    line.setSpacing(spacing)
    layout.addLayout(line)
    return line


def rule():
    box = QFrame()
    box.setFixedHeight(1)
    box.setStyleSheet("background:#E8EEF2;")
    return box


def section():
    widget = QWidget()
    box = QVBoxLayout(widget)
    box.setContentsMargins(0,0,0,0)
    box.setSpacing(10)
    return widget, box


class Preferences(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("转写设置")
        self.setMinimumWidth(435)
        box = QVBoxLayout(self)
        box.setContentsMargins(26,22,26,22)
        box.setSpacing(18)
        box.addWidget(label("转写设置", "font-size:21px;font-weight:600;"))
        form = QFormLayout()
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(16)
        box.addLayout(form)
        self.models = QComboBox()
        for key, name in MODELS.items():
            path = window.runtime.model(key)
            info = f"{path.stat().st_size/1e6:.1f} MB" if path.is_file() else "缺少文件"
            self.models.addItem(f"{name}   /   {info}", key)
        self.models.setCurrentIndex(self.models.findData(window.key))
        form.addRow("识别模型", self.models)
        self.threads = QSpinBox()
        self.threads.setRange(1, window.cores)
        self.threads.setValue(window.threads)
        form.addRow("CPU 线程", self.threads)
        self.vad = QComboBox()
        for key, name in (("balanced","均衡 · 推荐"), ("strict","严格 · 过滤更多噪声"), ("off","关闭 · 保留轻声")):
            self.vad.addItem(name, key)
        self.vad.setCurrentIndex(max(0, self.vad.findData(window.vad)))
        form.addRow("语音检测", self.vad)
        self.inputs = QComboBox()
        self.inputs.addItem("系统默认麦克风", "")
        for mic in QMediaDevices.audioInputs():
            self.inputs.addItem(mic.description(), bytes(mic.id()).hex())
        self.inputs.setCurrentIndex(max(0, self.inputs.findData(window.mic_id)))
        self.inputs.setMaximumWidth(320)
        form.addRow("录音设备", self.inputs)
        box.addWidget(rule())
        box.addWidget(label("Q8 适合日常转写，Q5 占用内存更小。\n模型在转写时加载，完成后自动释放。", MUTED))
        buttons = row(box)
        buttons.addStretch()
        buttons.addWidget(Button("取消","close",self.reject))
        buttons.addWidget(Button("保存设置","settings",self.accept,"main"))


def setup(w):
    w.setWindowTitle("YueSense  ·  粤语语音识别")
    w.setWindowIcon(QIcon(mark()))
    w.setMinimumSize(760, 620)
    w.resize(1000, 750)
    w.setAcceptDrops(True)
    w.setStyleSheet(STYLE)
    central, root = section()
    central.setObjectName("base")
    root.setSpacing(0)
    w.setCentralWidget(central)
    head = QFrame()
    head.setObjectName("top")
    head.setFixedHeight(74)
    top = QHBoxLayout(head)
    top.setContentsMargins(32,0,32,0)
    top.setSpacing(12)
    logo = label()
    logo.setPixmap(mark().scaled(38,38, Qt.KeepAspectRatio,Qt.SmoothTransformation))
    top.addWidget(logo)
    top.addWidget(label("YueSense", "font-family:'Segoe UI';font-size:24px;font-weight:700;color:#173747;"))
    top.addSpacing(4)
    top.addWidget(label("粤语语音识别","border-left:1px solid #D8E3E9;padding-left:16px;color:#506878;"))
    top.addStretch()
    w.state = label()
    top.addWidget(w.state)
    top.addSpacing(6)
    w.settings_btn = Button("设置","settings",w.settings_dialog,"outline",36)
    top.addWidget(w.settings_btn)
    root.addWidget(head)

    area, body = section()
    area.setMaximumWidth(1190)
    area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    wrapper = row(root,0)
    wrapper.addWidget(area)
    body.setContentsMargins(32,26,32,16)
    body.setSpacing(20)
    w.panel = AudioPanel()
    w.panel.setFixedHeight(240)
    layout = QVBoxLayout(w.panel)
    layout.setContentsMargins(26,16,26,16)
    layout.setSpacing(0)

    w.welcome, empty = section()
    empty.setSpacing(0)
    empty.addStretch()
    medallion = label(icon="cloud",size=31)
    medallion.setAlignment(Qt.AlignCenter)
    medallion.setFixedSize(56,56)
    medallion.setStyleSheet("background:#D9F1EE;border-radius:20px;")
    empty.addWidget(medallion,0,Qt.AlignCenter)
    empty.addSpacing(12)
    w.prompt = label("拖放音频文件到这里", "font-size:20px;font-weight:600;")
    empty.addWidget(w.prompt,0,Qt.AlignCenter)
    empty.addSpacing(6)
    empty.addWidget(label("支持 MP3、WAV、M4A、FLAC 等格式", MUTED),0,Qt.AlignCenter)
    empty.addSpacing(19)
    actions = row(empty,12)
    actions.addStretch()
    w.browse = Button("选择文件","folder",w.open_file,"main",42)
    w.mic = Button("麦克风录音","mic",w.start_recording,"outline",42)
    for b in (w.browse,w.mic):
        b.setMinimumWidth(135)
        actions.addWidget(b)
    actions.addStretch()
    empty.addStretch()
    layout.addWidget(w.welcome)

    w.loaded, ready = section()
    info = row(ready)
    info.addWidget(label(icon="wave",size=24))
    w.filename = label("",TITLE)
    w.filename.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
    info.addWidget(w.filename,1)
    w.replace = Button("更换文件","folder",w.open_file,"flat",34)
    w.new_mic = Button("录音","mic",w.start_recording,"flat",34)
    w.remove = Button("","close",w.clear_clip,"outline",34)
    w.remove.setFixedWidth(34)
    w.remove.setAccessibleName("移除音频")
    w.remove.setToolTip("移除音频")
    for b in (w.replace,w.new_mic,w.remove):
        info.addWidget(b)
    ready.addStretch()
    w.wave = Wave()
    w.wave.seek.connect(w.seek)
    ready.addWidget(w.wave)
    ready.addStretch()
    controls = row(ready)
    w.play = Button("","play",w.toggle_play,"outline",40)
    w.play.setFixedWidth(42)
    w.play.setAccessibleName("播放或暂停")
    w.play.setToolTip("播放 / 暂停")
    controls.addWidget(w.play)
    w.clock = label("00:00 / 00:00","font-family:Consolas;font-size:14px;color:#506876;")
    controls.addWidget(w.clock)
    controls.addStretch()
    w.start = Button("开始转写","wave",w.recognize,"main",42)
    w.start.setMinimumWidth(142)
    controls.addWidget(w.start)
    layout.addWidget(w.loaded)

    w.recording, rec = section()
    rec.addStretch()
    rec.addWidget(label("●  正在录音","color:#B54D55;font-size:15px;font-weight:600;"),0,Qt.AlignCenter)
    w.rec_time = label("00:00","font-family:Consolas;font-size:36px;font-weight:600;")
    rec.addWidget(w.rec_time,0,Qt.AlignCenter)
    rec_buttons = row(rec)
    rec_buttons.addStretch()
    rec_buttons.addWidget(Button("取消录音","close",lambda:w.finish_recording(False)))
    rec_buttons.addWidget(Button("结束录音","stop",lambda:w.finish_recording(True),"danger"))
    rec_buttons.addStretch()
    rec.addStretch()
    layout.addWidget(w.recording)

    w.working, job = section()
    job.addStretch()
    w.activity = label("",TITLE)
    job.addWidget(w.activity,0,Qt.AlignCenter)
    w.progress = QProgressBar()
    w.progress.setFixedHeight(6)
    w.progress.setTextVisible(False)
    w.progress.setMaximumWidth(460)
    w.progress.setMinimumWidth(340)
    w.progress.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    job.addWidget(w.progress,0,Qt.AlignHCenter)
    job.addSpacing(6)
    w.preview = label("", MUTED)
    w.preview.setTextFormat(Qt.PlainText)
    job.addWidget(w.preview,0,Qt.AlignCenter)
    actions = row(job)
    actions.addStretch()
    w.pause_job = Button("暂停","pause",w.toggle_job)
    actions.addWidget(w.pause_job)
    w.cancel = Button("取消","close",w.stop_job)
    actions.addWidget(w.cancel)
    actions.addStretch()
    job.addStretch()
    layout.addWidget(w.working)
    body.addWidget(w.panel)

    paper = QFrame()
    paper.setObjectName("paper")
    text_area = QVBoxLayout(paper)
    text_area.setContentsMargins(22,14,22,14)
    text_area.setSpacing(12)
    toolbar = row(text_area,9)
    toolbar.addWidget(label(icon="text",size=21))
    toolbar.addWidget(label("转写结果",TITLE))
    toolbar.addStretch()
    w.copy = Button("复制","copy",w.copy_text,"outline",35)
    w.save = Button("导出","save",w.save_text,"outline",35)
    toolbar.addWidget(w.copy)
    toolbar.addWidget(w.save)
    text_area.addWidget(rule())
    w.editor = QPlainTextEdit()
    w.editor.setAcceptDrops(False)
    w.editor.viewport().setAcceptDrops(False)
    w.editor.setAccessibleName("可编辑的粤语转写结果")
    w.editor.textChanged.connect(w.text_changed)
    text_area.addWidget(w.editor,1)
    w.hint = label("完成转写后，文字将在这里显示", "color:#748797;font-size:14px;")
    w.hint.setParent(w.editor.viewport())
    w.hint.setAttribute(Qt.WA_TransparentForMouseEvents)
    w.hint.adjustSize()
    w.note_icon = label(icon="text",size=36,color="#A5B8C5")
    w.note_icon.setParent(w.editor.viewport())
    w.note_icon.setAttribute(Qt.WA_TransparentForMouseEvents)
    w.note_icon.adjustSize()
    bottom = row(text_area)
    w.count = label("0 字",MUTED)
    bottom.addWidget(w.count)
    bottom.addStretch()
    w.notice = label("", MUTED)
    bottom.addWidget(w.notice)
    body.addWidget(paper,1)
    foot = row(body,7)
    foot.addWidget(label(icon="shield",size=16,color="#587C83"))
    foot.addWidget(label("本地离线处理，音频不会上传", MUTED))
    foot.addStretch()
    w.model_info = label("", MUTED)
    foot.addWidget(w.model_info)
    for keys, slot in (("Ctrl+O", w.open_file), ("Ctrl+S", w.save_text), ("Ctrl+Return", w.recognize)):
        QShortcut(QKeySequence(keys), w, slot)
