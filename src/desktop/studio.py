"""Local, per-clip subtitle editor with media preview."""
from bisect import bisect_right
from dataclasses import replace
from pathlib import Path
import wave

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QFileDialog, QHeaderView,
                               QTableView, QSizePolicy, QVBoxLayout, QWidget, QCheckBox)

from ..subtitles import Cue, merge, parse_time, render, split, stamp, validate
from ..review import save_review
from .service import export_text
from .view import confirm_action, MUTED, row
from .widgets import Button, Wave, label


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.sink = QVideoSink(self)
        self.sink.videoFrameChanged.connect(self.update_frame)
        self.image = None

    def update_frame(self, frame):
        if frame.isValid():
            self.image = frame.toImage()
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0B1325"))
        if self.image is not None and not self.image.isNull():
            size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
            box = self.rect()
            box.setSize(size)
            box.moveCenter(self.rect().center())
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(box, self.image)
        painter.end()


class CueTable(QAbstractTableModel):
    warning = Signal(str)
    changed = Signal(int)

    def __init__(self, cues, duration):
        super().__init__()
        self.duration = duration
        self.cues = tuple(cues)
        validate(self.cues, duration)
        self.saved = self.cues
        self.starts = [c.start for c in cues]
        self.active = -1
        self.past = []
        self.future = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.cues)

    def columnCount(self, parent=QModelIndex()):
        return 5

    def headerData(self, section, orientation, role):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return ("序号", "开始", "结束", "字幕内容","说话人")[section]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        i, j = index.row(), index.column()
        c = self.cues[i]
        if role in (Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole):
            number = "▶ " + str(i+1) if i == self.active else str(i+1)
            return (number, stamp(c.start), stamp(c.end), c.text, c.speaker)[j]
        if role == Qt.TextAlignmentRole and j < 3:
            return Qt.AlignCenter
        if role == Qt.BackgroundRole and i == self.active:
            return QColor("#CEE4FF")
        if role == Qt.ForegroundRole and i == self.active:
            return QColor("#09479B")

    def flags(self, index):
        flags = super().flags(index)
        return flags | Qt.ItemIsEditable if index.column() else flags

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid() or not index.column():
            return False
        i, j = index.row(), index.column()
        try:
            field = ("", "start", "end", "text","speaker")[j]
            change = value.strip() if j >= 3 else parse_time(value)
            if j==4 and (len(change)>20 or len(change.splitlines())>1):
                raise ValueError("说话人名称请使用 20 字以内的单行文字")
            c = replace(self.cues[i], **{field: change})
            if c != self.cues[i]:
                self.apply(i, 1, [c])
            return True
        except ValueError as exc:
            self.warning.emit(str(exc))
            return False

    def apply(self, i, count, new):
        cues = self.cues[:i] + tuple(new) + self.cues[i+count:]
        validate(cues, self.duration)
        self.past.append((self.cues, i))
        self.past = self.past[-80:]
        self.future.clear()
        self.load(cues, i)

    def restore(self, redo=False):
        source, dest = (self.future, self.past) if redo else (self.past, self.future)
        if source:
            cues, i = source.pop()
            dest.append((self.cues, i))
            self.load(cues, i)

    def load(self, cues, index):
        same = len(cues) == len(self.cues)
        if not same:
            self.beginResetModel()
        self.cues = cues
        self.starts = [c.start for c in cues]
        if same:
            self.dataChanged.emit(self.index(index, 0), self.index(index, 4))
        else:
            self.active = -1
            self.endResetModel()
        self.changed.emit(min(len(cues)-1, index))

    def highlight(self, ms):
        i = bisect_right(self.starts, ms)-1
        if i >= 0 and ms >= self.cues[i].end:
            i = -1
        old, self.active = self.active, i
        if old != i:
            for n in (old, i):
                if n >= 0:
                    self.dataChanged.emit(self.index(n, 0), self.index(n, 4),
                                          [Qt.DisplayRole, Qt.BackgroundRole, Qt.ForegroundRole])
        return i


class SpeakerOption(QCheckBox):
    """Preserve checkbox semantics with a visible on/off indicator on dark Windows palettes."""
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(1, (self.height()-18)//2)
        p.setPen(QPen(QColor("#0566D9" if self.hasFocus() or self.isChecked() else "#8996AB"), 1.5))
        p.setBrush(QColor("#0566D9" if self.isChecked() else "#FFFFFF"))
        p.drawRoundedRect(0,0,18,18,5,5)
        if self.isChecked():
            p.setPen(QPen(Qt.white, 2))
            p.drawLine(4,9,8,13)
            p.drawLine(8,13,14,5)


class Studio(QDialog):
    def __init__(self, parent, clip, model):
        super().__init__(parent)
        self.setWindowTitle("字幕工作台 · YueSense")
        self.resize(1080, 716)
        self.setMinimumSize(820, 565)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.clip = clip
        self.model = model
        self.ms = 0
        self.player = QMediaPlayer(self)
        self.output = QAudioOutput(self)
        self.player.setAudioOutput(self.output)
        self.setStyleSheet("""
            QDialog {background:#F5F6F9;}
            QTableView {background:white;color:#202B40;border:1px solid #DDE3EE;
                        border-radius:13px;outline:0;selection-background-color:#DBEAF9;
                        selection-color:#143D60;}
            QTableView::item {padding:4px;border-bottom:1px solid #EDF1F5;}
            QTableView::item:selected {background:#D8E9FF;color:#063E84;}
            QTableView::item:hover:!selected {background:#F0F5FF;}
            QTableView QLineEdit {background:white;color:#143D60;selection-background-color:#075ECD;
                                  selection-color:white;border:2px solid #116EE6;}
            QHeaderView::section {background:#E9EFF8;color:#374D70;font-weight:600;
                                  border:0;padding:8px;}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22,18,22,18)
        layout.setSpacing(12)
        head = row(layout)
        head.addWidget(label("字幕工作台", "font-size:23px;font-weight:600;"))
        title = label(self.fontMetrics().elidedText(clip.title, Qt.ElideMiddle, 265), MUTED)
        title.setToolTip(clip.title)
        title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        head.addWidget(title,1)
        self.review_button = Button("保存校对样本", "pen", self.review, "outline")
        self.review_button.setToolTip("只保存当前行对应的音频和校对文字，供后续训练使用")
        head.addWidget(self.review_button)
        self.export_button = Button("导出字幕","save",self.export,"main")
        head.addWidget(self.export_button)
        head.addWidget(Button("返回转写","arrow",self.close))
        self.video = Preview()
        self.video.setMinimumHeight(110)
        self.video.setVisible(bool(clip.video))
        if clip.video:
            self.player.setVideoSink(self.video.sink)
        layout.addWidget(self.video, 4)
        self.caption = label("", "color:white;background:#172740;border-radius:13px;font-size:19px;padding:10px;")
        self.caption.setAlignment(Qt.AlignCenter)
        self.caption.setMinimumHeight(50)
        self.caption.setMinimumWidth(1)
        self.caption.setWordWrap(True)
        self.caption.setMaximumHeight(84)
        layout.addWidget(self.caption)
        controls = row(layout)
        self.play = Button("", "play", self.toggle, "accent", 40)
        self.play.setFixedWidth(44)
        self.play.setAccessibleName("播放或暂停")
        controls.addWidget(self.play)
        self.clock = label("", "font:14px Consolas;color:#273A57;")
        controls.addWidget(self.clock)
        self.wave = Wave()
        self.wave.duration_ms = model.duration
        self.wave.levels = clip.levels
        self.wave.seek.connect(lambda f: self.seek(round(f*model.duration)))
        controls.addWidget(self.wave, 1)
        tools = row(layout, 7)
        self.add = Button("添加","plus",lambda:self.change("add"),"outline",34)
        self.divide = Button("拆分","pen",lambda:self.change("split"),"outline",34)
        self.join = Button("合并下条","plus",lambda:self.change("merge"),"outline",34)
        self.remove = Button("删除","close",lambda:self.change("remove"),"outline",34)
        self.undo = Button("", "undo", lambda:model.restore(), "outline",34)
        self.redo = Button("", "redo", lambda:model.restore(True), "outline",34)
        for button, tip in ((self.add,"在播放位置的空隙添加字幕"), (self.divide,"按播放位置拆分，未定位时取中点"),
                            (self.join,"合并所选字幕与下一条"),(self.remove,"删除所选字幕"),
                            (self.undo,"撤销"),(self.redo,"重做")):
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            if button in (self.undo, self.redo):
                button.setFixedWidth(36)
            tools.addWidget(button)
        tools.addStretch()
        self.names = SpeakerOption("导出说话人")
        self.names.setStyleSheet("QCheckBox {color:#314E78; spacing:6px;} QCheckBox::indicator {width:20px;height:22px;background:transparent;border:none;}")
        tools.addWidget(self.names)
        self.count = label("", MUTED)
        tools.addWidget(self.count)
        self.table = QTableView()
        self.table.setModel(model)
        self.table.setColumnWidth(4,100)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(43)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        for col, width in enumerate((62,140,140)):
            self.table.setColumnWidth(col,width)
        self.table.horizontalHeader().setSectionResizeMode(3,QHeaderView.Stretch)
        self.table.setMinimumHeight(124)
        layout.addWidget(self.table, 5)
        self.note = label("", MUTED)
        layout.addWidget(self.note)
        self.table.clicked.connect(self.jump)
        self.table.doubleClicked.connect(lambda _: self.player.pause())
        self.table.selectionModel().currentRowChanged.connect(self.buttons)
        model.changed.connect(self.changed)
        model.warning.connect(self.warn)
        self.player.positionChanged.connect(self.position)
        self.player.playbackStateChanged.connect(self.play_state)
        self.player.errorOccurred.connect(self.media_error)
        self.player.setSource(QUrl.fromLocalFile(str(clip.video or clip.path)))
        for button in self.findChildren(Button):
            button.setAutoDefault(False)
        if model.cues:
            self.table.selectRow(0)
        self.buttons()
        self.position(0)
        self.note.setText("编号只在本次录音内有效。双击可改说话人、文字或时间，请复核重叠和短回应。" if any(c.speaker for c in model.cues)
                          else "单击定位，双击修改时间或文字。字幕按语音片段估时，请在导出前校准。" if model.cues
                          else "未检测到可用字幕，点击波形定位后可手动添加。")

    def warn(self, message):
        self.note.setStyleSheet("color:#A02B36;font-size:13px;")
        self.note.setText(message)

    def media_error(self, *_):
        if self.video.isVisible():
            self.video.hide()
            self.player.setVideoSink(None)
            self.player.setSource(QUrl.fromLocalFile(str(self.clip.path)))
            self.warn("无法预览视频，已切换到提取的音轨。")
        else:
            self.warn("无法播放，请检查文件和播放设备。")

    def play_state(self, state):
        self.play.set_action("", "pause" if state == QMediaPlayer.PlayingState else "play")
        if state == QMediaPlayer.PlayingState and self.model.active >= 0:
            self.table.selectRow(self.model.active)

    def toggle(self):
        if self.player.isPlaying():
            self.player.pause()
        else:
            if self.ms >= self.model.duration:
                self.seek(0)
            self.player.play()

    def seek(self, ms):
        self.player.setPosition(ms)
        self.position(ms)

    def jump(self, index):
        if index.isValid():
            self.seek(self.model.cues[index.row()].start)

    def position(self, ms):
        self.ms = min(self.model.duration, max(0, ms))
        self.clock.setText(stamp(self.ms)+" / "+stamp(self.model.duration)[:-4])
        self.wave.fraction = self.ms/self.model.duration
        self.wave.update()
        last = self.model.active
        i = self.model.highlight(self.ms)
        self.caption.setText(self.labeled(self.model.cues[i]) if i >= 0 else "—")
        if i >= 0 and last != i and self.player.isPlaying() and self.table.state() != QAbstractItemView.EditingState:
            self.table.selectRow(i)
            self.table.scrollTo(self.model.index(i,0))

    def buttons(self, *_):
        m = self.model
        i = self.table.currentIndex().row()
        self.count.setText(f"{len(m.cues)} 条" + ("  ·  未导出" if m.cues != m.saved else ""))
        self.remove.setEnabled(i >= 0)
        self.review_button.setEnabled(0 <= i < len(m.cues))
        self.divide.setEnabled(i >= 0)
        self.join.setEnabled(0 <= i < len(m.cues)-1)
        self.undo.setEnabled(bool(m.past))
        self.redo.setEnabled(bool(m.future))
        self.export_button.setEnabled(bool(m.cues))

    def changed(self, i):
        if i >= 0:
            self.table.selectRow(i)
        self.buttons()
        self.position(self.ms)
        self.note.setStyleSheet(MUTED)
        self.note.setText("修改已保留在当前会话中。请在更换音频或退出前导出字幕。")

    def change(self, operation):
        self.player.pause()
        m = self.model
        i = self.table.currentIndex().row()
        try:
            if operation == "add":
                i = bisect_right(m.starts, self.ms)
                if i and m.cues[i-1].end > self.ms:
                    raise ValueError("播放位置已有字幕，请拆分该条，或点击波形中的空隙。")
                end = min(self.ms+2000, m.cues[i].start if i<len(m.cues) else m.duration)
                if end <= self.ms:
                    raise ValueError("请将播放位置移到媒体结束前。")
                m.apply(i, 0, [Cue(self.ms, end, "新字幕")])
                self.table.setCurrentIndex(m.index(i,3))
                self.table.edit(m.index(i,3))
            elif i >= 0:
                if operation == "remove":
                    m.apply(i, 1, [])
                elif operation == "merge":
                    if i+1 < len(m.cues):
                        m.apply(i, 2, [merge(*m.cues[i:i+2])])
                else:
                    m.apply(i, 1, split(m.cues[i], self.ms))
        except ValueError as exc:
            self.warn(str(exc))

    def review(self):
        self.player.pause()
        index = self.table.currentIndex().row()
        if not 0 <= index < len(self.model.cues):
            return
        cue = self.model.cues[index]
        if not confirm_action(self, "确认保存校对样本？",
                              f"第 {index+1} 条将保存为本地音频和文字。请确认有权用于训练，且已听过并核对文字和起止时间。不会自动上传或训练。",
                              "已核对，保存", "取消"):
            return
        folder = QFileDialog.getExistingDirectory(self, "选择校对样本保存目录")
        if not folder:
            return
        try:
            dest = save_review(self.clip.path, cue, folder)
        except ValueError as exc:
            self.warn(str(exc))
        except (EOFError, wave.Error, OSError):
            self.warn("无法保存样本，请检查音频、磁盘空间和文件夹权限。")
        else:
            self.note.setStyleSheet(MUTED)
            self.note.setText(f"已保存第 {index+1} 条校对样本 {dest.name}，完整字幕请另行导出。")

    @staticmethod
    def labeled(cue):
        return f"【{cue.speaker}】{cue.text}" if cue.speaker else cue.text

    def export(self):
        self.player.pause()
        path, selected = QFileDialog.getSaveFileName(
            self, "导出字幕", Path(self.clip.title).stem,
            "SubRip (*.srt);;WebVTT (*.vtt);;ASS (*.ass);;纯文本 (*.txt)")
        if not path:
            return
        dest = Path(path)
        suffix = next((s for s in (".srt",".vtt",".ass",".txt") if "*"+s in selected), ".srt")
        if dest.suffix.lower() != suffix:
            dest = Path(str(dest)+suffix)
            if dest.exists() and not confirm_action(self,"覆盖文件？","已有字幕将被替换。","覆盖文件","取消"):
                return
        try:
            cues = self.model.cues
            if self.names.isChecked():
                cues = [replace(c,text=self.labeled(c)) for c in cues]
            export_text(dest, render(cues, suffix[1:], self.model.duration), {})
        except (ValueError, OSError) as exc:
            self.warn(str(exc) if isinstance(exc,ValueError) else "导出失败，请检查权限或文件占用。")
            return
        if suffix != ".txt":
            self.model.saved = self.model.cues
        self.buttons()
        self.note.setStyleSheet(MUTED)
        self.note.setText("已导出 "+self.fontMetrics().elidedText(dest.name,Qt.ElideMiddle,440)
                          + ("（TXT 不含时间）" if suffix == ".txt" else ""))

    def done(self, result):
        self.player.stop()
        self.player.setSource(QUrl())
        super().done(result)
