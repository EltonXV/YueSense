from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QKeySequence, QShortcut, QTextDocument
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFrame, QPlainTextEdit,
                               QDialog, QSpinBox, QFormLayout, QProgressBar, QSizePolicy,
                               QPushButton, QLineEdit)
from PySide6.QtMultimedia import QMediaDevices
from .correction_review import review_editor
from .service import MODELS
from .widgets import AudioPanel, Button, CaptionSwitch, Choice, RecordingMeter, Wave, mark, label


STYLE = """
QWidget { color:#1D2330; font-family:"Microsoft YaHei UI"; font-size:14px; }
QMainWindow, QWidget#base { background:#F5F6F9; }
QDialog, QFrame#top { background:#FFFFFF; }
QFrame#top { border-bottom:1px solid #DFE7ED; }
QFrame#paper { border:1px solid #DEE6ED; background:white; border-radius:20px; }
QPlainTextEdit { color:#1D2330; font-size:18px; border:1px solid transparent; border-radius:10px; padding:9px; background:white; selection-background-color:#BFD9FF; selection-color:#122E36; }
QPlainTextEdit:hover {border-color:#E9EDF4;}
QPlainTextEdit:focus {border-color:#4387EB; background:white;}
QComboBox, QSpinBox {color:#1C2941; border:1px solid #BDC9DD; border-radius:8px; padding:8px 11px; min-height:22px; background:#F7F9FC;}
QComboBox {padding-right:43px;}
QComboBox:hover, QSpinBox:hover {border-color:#1C68CC; background:#F1F6FF;}
QComboBox:focus, QSpinBox:focus, QComboBox:on {border-color:#0563D7; background:white;}
QComboBox::drop-down {width:37px; border-left:1px solid #BCD1F2; border-top-right-radius:7px; border-bottom-right-radius:7px; background:#DFECFF;}
QComboBox::drop-down:hover {background:#CDDEFC;}
QComboBox::drop-down:on {background:#B6CEFA;}
QComboBox::down-arrow {image:none; border:none;}
QComboBox QAbstractItemView {color:#1C2941; border:1px solid #BDC9DD; outline:0; padding:4px; selection-background-color:#0863D6; selection-color:white; background:white;}
QComboBox QAbstractItemView::item {min-height:32px; padding:2px 8px;}
QComboBox QAbstractItemView::item:selected {color:white;background:#0863D6;}
QToolTip { color:white; background:#213B4A; border:0; padding:5px; }
QLineEdit {color:#202631; background:#F6F8FB; border:1px solid #CCD5E2; border-radius:9px; padding:7px 12px; selection-background-color:#C1DBFF; selection-color:#112A55;}
QLineEdit:focus {border-color:#0863D6;}
QSpinBox QLineEdit {padding:0; border:none; background:transparent;}
QProgressBar {background:#DFE9F7;border:none;border-radius:3px;}
QProgressBar::chunk {background:#136BE9;border-radius:3px;}
"""
MUTED = "color:#56647A;font-size:13px;"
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


class FindBar(QWidget):
    """Search the existing document without rewriting the transcript or its undo history."""
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.query = QLineEdit()
        self.query.setPlaceholderText("查找转写内容")
        self.query.setAccessibleName("查找转写内容")
        self.query.setClearButtonEnabled(True)
        layout.addWidget(self.query, 1)
        self.feedback = label("", MUTED)
        layout.addWidget(self.feedback)
        for name, icon, action in (("上一处", "prev", lambda: self.jump(True)),
                                   ("下一处", "next", self.jump), ("关闭查找", "close", self.dismiss)):
            button = Button("", icon, action, "flat", 34)
            button.setFixedWidth(36)
            button.setToolTip(name)
            button.setAccessibleName(name)
            layout.addWidget(button)
        self.query.returnPressed.connect(self.jump)
        self.query.textChanged.connect(self.reset)
        editor.textChanged.connect(self.reset)
        for shortcut, action in (("Escape", self.dismiss), ("Shift+Return", lambda: self.jump(True))):
            key = QShortcut(QKeySequence(shortcut), self)
            key.setContext(Qt.WidgetWithChildrenShortcut)
            key.activated.connect(action)
        self.hide()

    def reset(self):
        self.feedback.clear()

    def reveal(self):
        selected = self.editor.textCursor().selectedText()
        if selected and len(selected) <= 80:
            self.query.setText(selected)
        self.show()
        self.query.setFocus()
        self.query.selectAll()

    def dismiss(self):
        self.hide()
        self.editor.setFocus()

    def jump(self, backwards=False):
        query = self.query.text()
        if not query:
            return
        doc = self.editor.document()
        flags = QTextDocument.FindBackward if backwards else QTextDocument.FindFlags()
        cursor = self.editor.textCursor()
        pos = cursor.selectionStart() if backwards else cursor.selectionEnd()
        match = doc.find(query, pos, flags)
        wrapped = match.isNull()
        if wrapped:
            match = doc.find(query, doc.characterCount()-1 if backwards else 0, flags)
        if match.isNull():
            self.feedback.setText("未找到")
            return
        self.editor.setTextCursor(match)
        self.editor.ensureCursorVisible()
        self.feedback.setText(("已回到末尾" if backwards else "已回到开头") if wrapped else "")


class Confirmation(QDialog):
    """Keep button surfaces and text paired even with a dark Windows palette."""
    def __init__(self, parent, heading, explanation, action, keep):
        super().__init__(parent)
        self.setWindowTitle("YueSense")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(400)
        self.setStyleSheet("""
            QDialog { background: #FFFFFF; }
            QPushButton { font-size: 15px; font-weight: 600; padding: 8px 16px;
                          min-width: 76px; min-height: 22px; border-radius: 8px; }
            QPushButton#keep { color: #FFFFFF; background: #0863D6; border: 2px solid #0863D6; }
            QPushButton#keep:hover { background: #054DA9; }
            QPushButton#keep:pressed { background: #003C90; }
            QPushButton#keep:focus { border-color: #092D6B; }
            QPushButton#action { color: #972D38; background: #FFF5F5; border: 2px solid #E8B5BA; }
            QPushButton#action:hover { background: #FCE5E7; }
            QPushButton#action:pressed { background: #F6D3D6; }
            QPushButton#action:focus { border-color: #972D38; }
        """)
        box = QVBoxLayout(self)
        box.setContentsMargins(24, 22, 24, 22)
        box.setSpacing(10)
        box.addWidget(label(heading, "font-size:18px;font-weight:600;color:#183244;"))
        body = label(explanation, "font-size:15px;color:#40566A;")
        body.setWordWrap(True)
        box.addWidget(body)
        box.addSpacing(12)
        buttons = row(box, 12)
        buttons.addStretch()
        self.action = QPushButton(action)
        self.action.setObjectName("action")
        self.action.setAutoDefault(False)
        self.action.clicked.connect(self.accept)
        self.keep = QPushButton(keep)
        self.keep.setObjectName("keep")
        self.keep.clicked.connect(self.reject)
        self.keep.setDefault(True)
        buttons.addWidget(self.action)
        buttons.addWidget(self.keep)
        self.keep.setFocus()
        self.adjustSize()


def confirm_action(parent, heading, explanation, action, keep):
    dialog = Confirmation(parent, heading, explanation, action, keep)
    result = dialog.exec()
    dialog.deleteLater()
    return result == QDialog.Accepted


class Preferences(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("转写设置")
        self.setMinimumWidth(490)
        box = QVBoxLayout(self)
        box.setContentsMargins(26,22,26,22)
        box.setSpacing(18)
        box.addWidget(label("转写设置", "font-size:23px;font-weight:600;"))
        box.addWidget(label("更改将在下一次录音或转写时生效", MUTED))
        form = QFormLayout()
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(16)
        box.addLayout(form)
        self.models = Choice()
        for key, name in MODELS.items():
            if not window.runtime.ready(key) and key != window.key:
                continue
            path = window.runtime.model(key)
            info = f"{path.stat().st_size/1e6:.1f} MB" if path.is_file() else "缺少文件"
            self.models.addItem(f"{name}   /   {info}", key)
        self.models.setCurrentIndex(self.models.findData(window.key))
        form.addRow("识别模型", self.models)
        self.threads = QSpinBox()
        self.threads.setRange(1, window.cores)
        self.threads.setValue(window.threads)
        self.threads.setButtonSymbols(QSpinBox.NoButtons)
        self.threads.setAlignment(Qt.AlignCenter)
        self.threads.setAccessibleName("CPU 线程数")
        stepper = QHBoxLayout()
        stepper.setSpacing(7)
        self.less = Button("", "minus", self.threads.stepDown, "accent", 40)
        self.more = Button("", "plus", self.threads.stepUp, "accent", 40)
        for button, name in ((self.less,"减少线程"), (self.more,"增加线程")):
            button.setFixedWidth(42)
            button.setAccessibleName(name)
            button.setToolTip(name)
            button.setAutoRepeat(True)
            button.setAutoDefault(False)
        stepper.addWidget(self.less)
        stepper.addWidget(self.threads,1)
        stepper.addWidget(self.more)
        self.threads.valueChanged.connect(self.update_steps)
        self.update_steps()
        form.addRow("CPU 线程", stepper)
        self.vad = Choice()
        for key, name in (("balanced","均衡 · 推荐"), ("strict","严格 · 过滤更多噪声"), ("off","关闭 · 保留轻声")):
            self.vad.addItem(name, key)
        self.vad.setCurrentIndex(max(0, self.vad.findData(window.vad)))
        self.vad.setToolTip("多人版使用 Q8 + 均衡进行说话人区分和字幕强制对齐。严格模式和 Q5 使用轻量流程。")
        form.addRow("语音检测", self.vad)
        self.inputs = Choice()
        self.inputs.addItem("系统默认麦克风", "")
        for mic in QMediaDevices.audioInputs():
            self.inputs.addItem(mic.description(), bytes(mic.id()).hex())
        self.inputs.setCurrentIndex(max(0, self.inputs.findData(window.mic_id)))
        self.inputs.setSizeAdjustPolicy(Choice.AdjustToMinimumContentsLengthWithIcon)
        self.inputs.setMinimumContentsLength(14)
        self.inputs.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
        form.addRow("录音设备", self.inputs)
        box.addWidget(rule())
        self.description = label("", MUTED)
        self.description.setWordWrap(True)
        box.addWidget(self.description)
        self.models.currentIndexChanged.connect(self.describe_model)
        self.describe_model()
        buttons = row(box)
        buttons.addStretch()
        buttons.addWidget(Button("取消","close",self.reject))
        buttons.addWidget(Button("保存设置","settings",self.accept,"main"))

    def describe_model(self):
        self.description.setText({
            "v1": "日常推荐。适合通用转写和字幕校对。",
            "v3": "适合多人交谈。选择均衡语音检测可区分说话人。",
            "v4": "针对广州日常口语微调，供本地非商业实验使用。",
            "q5_0": "轻量模式占用更少内存，不启用说话人区分和强制对齐。"
        }.get(self.models.currentData(), "模型在本地加载，转写完成后释放。"))

    def update_steps(self):
        self.less.setEnabled(self.threads.value() > self.threads.minimum())
        self.more.setEnabled(self.threads.value() < self.threads.maximum())


def setup(w):
    w.setWindowTitle("YueSense  ·  粤语语音识别")
    w.setWindowIcon(mark())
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
    head.setFixedHeight(68)
    top = QHBoxLayout(head)
    top.setContentsMargins(32,0,32,0)
    top.setSpacing(12)
    logo = label()
    logo.setPixmap(w.windowIcon().pixmap(QSize(36, 36), w.devicePixelRatioF()))
    top.addWidget(logo)
    top.addWidget(label("YueSense", "font-family:'Segoe UI';font-size:23px;font-weight:700;color:#171D28;"))
    top.addSpacing(4)
    top.addWidget(label("粤语语音识别","border-left:1px solid #D9DEE6;padding-left:16px;color:#536179;"),0,Qt.AlignVCenter)
    top.addStretch()
    w.state = label()
    w.mic = Button("录音","mic",w.start_recording,"flat",38)
    w.mic.setToolTip("开始录音，可随时开关实时字幕")
    w.projects_btn = Button("工程", "folder", lambda: None, "flat", 38)
    from PySide6.QtWidgets import QMenu
    menu = QMenu(w.projects_btn)
    menu.setStyleSheet("QMenu {background:white;color:#182D49;padding:5px;} QMenu::item {padding:8px 18px;} QMenu::item:selected {background:#E4EFFF;}")
    menu.addAction("打开工程…",lambda:w.choose_project())
    menu.addAction("恢复自动备份…",lambda:w.choose_project(True))
    w.projects_btn.setMenu(menu)
    top.addWidget(w.projects_btn)
    top.addWidget(w.mic)
    separator = QFrame()
    separator.setFixedSize(1,22)
    separator.setStyleSheet("background:#DCE1E9;")
    top.addWidget(separator)
    w.settings_btn = Button("设置","settings",w.settings_dialog,"flat",38)
    top.addWidget(w.settings_btn)
    root.addWidget(head)

    area, body = section()
    area.setMaximumWidth(1190)
    area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    wrapper = row(root,0)
    wrapper.addWidget(area)
    body.setContentsMargins(28,22,28,16)
    body.setSpacing(16)
    w.panel = AudioPanel()
    w.panel.setFixedHeight(224)
    layout = QVBoxLayout(w.panel)
    layout.setContentsMargins(32,18,32,18)
    layout.setSpacing(0)

    w.welcome, empty = section()
    empty.setSpacing(0)
    empty.addStretch()
    w.prompt = label("拖入音频或视频", "font-size:29px;font-weight:700;color:#152847;")
    empty.addWidget(w.prompt)
    empty.addSpacing(8)
    empty.addWidget(label("支持 MP3、WAV、M4A、MP4、MOV 等格式", "font-size:14px;color:#485D7A;"))
    empty.addSpacing(24)
    actions = row(empty,12)
    w.browse = Button("选择文件","folder",w.open_file,"main",44)
    w.browse.setToolTip("打开音频或视频 (Ctrl+O)")
    w.subtitle_import = Button("生成字幕","captions",w.import_subtitles,"outline",44)
    w.subtitle_import.setToolTip("选择文件，识别后直接打开字幕工作台")
    for b in (w.browse,w.subtitle_import):
        b.setMinimumWidth(132)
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
    w.remove = Button("","close",w.clear_clip,"outline",34)
    w.remove.setFixedWidth(34)
    w.remove.setAccessibleName("移除音频")
    w.remove.setToolTip("移除音频")
    for b in (w.replace,w.remove):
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
    w.subtitle_btn = Button("生成字幕","text",w.open_studio,"accent",42)
    controls.addWidget(w.subtitle_btn)
    w.start = Button("开始转写","wave",w.recognize,"main",42)
    w.start.setMinimumWidth(142)
    controls.addWidget(w.start)
    layout.addWidget(w.loaded)

    w.live_panel, live = section()
    live.setSpacing(5)
    heading = row(live)
    w.live_clock = label("", "font-size:16px;font-weight:600;color:#BE303C;")
    heading.addWidget(w.live_clock)
    heading.addStretch()
    w.captions = CaptionSwitch()
    w.captions.clicked.connect(w.toggle_captions)
    heading.addWidget(w.captions)
    w.meter = RecordingMeter()
    live.addWidget(w.meter,0,Qt.AlignCenter)
    w.interim = label("", "font-size:19px;color:#365A78;")
    w.interim.setTextFormat(Qt.PlainText)
    live.addWidget(w.interim,0,Qt.AlignCenter)
    w.live_status = label("", MUTED)
    live.addWidget(w.live_status,0,Qt.AlignCenter)
    buttons = row(live)
    buttons.addStretch()
    w.live_cancel = Button("取消录音","close",lambda:w.stop_live(True))
    w.live_finish = Button("结束录音","stop",lambda:w.stop_live(False),"danger")
    buttons.addWidget(w.live_cancel)
    buttons.addWidget(w.live_finish)
    buttons.addStretch()
    live.addStretch()
    layout.addWidget(w.live_panel)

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
    toolbar = row(text_area,6)
    toolbar.addWidget(label(icon="text",size=21))
    toolbar.addWidget(label("转写结果",TITLE))
    toolbar.addStretch()
    w.copy = Button("复制","copy",w.copy_text,"flat",35)
    w.save = Button("导出","save",w.save_text,"accent",35)
    toolbar.addWidget(w.copy)
    toolbar.addWidget(w.save)
    text_area.addWidget(rule())
    w.editor = QPlainTextEdit()
    w.editor.setTabChangesFocus(True)
    w.editor.setCursorWidth(2)
    w.edit = Button("编辑","pen",w.focus_editor,"flat",35)
    w.undo = Button("","undo",w.editor.undo,"flat",35)
    w.redo = Button("","redo",w.editor.redo,"flat",35)
    for button, name in ((w.undo,"撤销 (Ctrl+Z)"),(w.redo,"重做 (Ctrl+Y)")):
        button.setFixedWidth(37)
        button.setToolTip(name)
        button.setAccessibleName(name)
        button.setEnabled(False)
    toolbar.insertWidget(3, w.edit)
    toolbar.insertWidget(4, w.undo)
    toolbar.insertWidget(5, w.redo)
    w.search_bar = FindBar(w.editor)
    w.search_btn = Button("", "find", w.search_bar.reveal, "flat", 35)
    w.search_btn.setFixedWidth(37)
    w.search_btn.setAccessibleName("查找转写内容")
    w.search_btn.setToolTip("查找 (Ctrl+F)")
    toolbar.insertWidget(6, w.search_btn)
    w.correct = Button("纠错建议", "pen", lambda: review_editor(w), "flat", 35)
    w.correct.setToolTip("检查粤语用字，可选中部分文字单独校对")
    toolbar.insertWidget(7, w.correct)
    text_area.addWidget(w.search_bar)
    w.editor.undoAvailable.connect(w.update_edit_actions)
    w.editor.redoAvailable.connect(w.update_edit_actions)
    w.editor.setAcceptDrops(False)
    w.editor.viewport().setAcceptDrops(False)
    w.editor.setAccessibleName("可编辑的粤语转写结果")
    w.editor.textChanged.connect(w.text_changed)
    text_area.addWidget(w.editor,1)
    w.hint = label("在这里输入、粘贴或校对转写内容", "color:#596B85;font-size:15px;")
    w.hint.setParent(w.editor.viewport())
    w.hint.setAttribute(Qt.WA_TransparentForMouseEvents)
    w.hint.adjustSize()
    w.note_icon = label(icon="pen",size=32,color="#8296B6")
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
    foot.addWidget(label(icon="shield",size=16,color="#536985"))
    foot.addWidget(label("仅在本机处理", MUTED))
    foot.addStretch()
    w.model_info = label("", MUTED)
    foot.addWidget(w.model_info)
    foot.addSpacing(9)
    foot.addWidget(w.state)
    w.browse.setFocus(Qt.OtherFocusReason)
    for keys, slot in (("Ctrl+F", w.search_bar.reveal), ("Ctrl+,",w.settings_btn.click), ("Ctrl+O", w.open_file), ("Ctrl+S", w.save_text), ("Ctrl+Return", w.recognize)):
        QShortcut(QKeySequence(keys), w, slot)
