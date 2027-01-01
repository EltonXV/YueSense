"""Video cue list and a single-cue editor sharing the studio's undo model."""
from dataclasses import replace

from PySide6.QtCore import QRect, Qt, Signal, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QPlainTextEdit, QStyle,
                               QStyledItemDelegate, QTableView, QVBoxLayout)

from ..subtitles import parse_time, stamp
from ..asr.confidence import needs_review
from .widgets import Button


def action_rect(rect):
    return QRect(rect.right()-64, rect.center().y()-16, 54, 32)


def body_rect(rect):
    return rect.adjusted(14, 32, -75, -10)


WRAP = Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap | Qt.TextWrapAnywhere


class SentenceDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        model = index.model()
        cue = model.cues[index.row()]
        active = index.row() == model.active
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        rect = option.rect
        painter.save()
        painter.setClipRect(rect)
        bg = "#E7F1FF" if selected else "#F3F7FD" if hover or active else "#FFFFFF"
        painter.fillRect(rect, QColor(bg))
        if active:
            painter.fillRect(rect.left(), rect.top()+6, 3, rect.height()-12, QColor("#0868D8"))
        painter.setPen(QColor("#E2E8F1"))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        font = QFont(option.font)
        font.setPixelSize(12)
        painter.setFont(font)
        painter.setPen(QColor("#095BB6" if active or selected else "#536782"))
        info = rect.adjusted(14, 9, -12, 0)
        info.setHeight(19)
        timing = f"{index.row()+1:02}   {stamp(cue.start)}  –  {stamp(cue.end)}"
        if needs_review(model.scores.get(cue)):
            painter.setPen(QColor("#975200"))
            timing = "待核 "+timing
        painter.drawText(info, Qt.AlignLeft | Qt.AlignVCenter,
                         QFontMetrics(font).elidedText(timing + "   " + cue.speaker, Qt.ElideRight, info.width()))
        painter.setFont(option.font)
        painter.setPen(QColor("#123C72" if selected else "#17273D"))
        painter.drawText(body_rect(rect), WRAP, cue.text)
        button = action_rect(rect)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#1264C7" if hover or selected else "#EDF4FE"))
        painter.drawRoundedRect(button, 8, 8)
        painter.setPen(QColor("white" if hover or selected else "#115AAE"))
        painter.drawText(button, Qt.AlignCenter, "修改")
        painter.restore()


class SentenceList(QTableView):
    modify = Signal(int)

    def __init__(self, model):
        super().__init__()
        self.setAccessibleName("字幕列表，按 F2 修改当前句")
        self.setStyleSheet("QTableView {font-size:15px;}")
        self.setModel(model)
        self.setItemDelegate(SentenceDelegate(self))
        self.setMouseTracking(True)
        self.setShowGrid(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.horizontalHeader().hide()
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(72)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        for column in (0, 1, 2, 4):
            self.hideColumn(column)
        self.setMinimumWidth(322)
        self.resize_timer = QTimer(self)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.timeout.connect(self.fit_rows)
        model.changed.connect(self.fit_rows)
        self.doubleClicked.connect(lambda index: self.modify.emit(index.row()))
        QShortcut(QKeySequence("F2"), self, activated=self.edit_current,
                  context=Qt.WidgetWithChildrenShortcut)

    def edit_current(self):
        if self.currentIndex().isValid():
            self.modify.emit(self.currentIndex().row())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resize_timer.start(90)

    def fit_rows(self, *_):
        metrics = self.fontMetrics()
        bounds = QRect(0, 0, max(1, self.viewport().width()-89), 100000)
        for i, cue in enumerate(self.model().cues):
            height = max(72, metrics.boundingRect(bounds, WRAP, cue.text).height()+44)
            if self.rowHeight(i) != height:
                self.setRowHeight(i, height)
        self.viewport().update()

    def mouseMoveEvent(self, event):
        index = self.indexAt(event.position().toPoint())
        over = index.isValid() and action_rect(self.visualRect(index)).contains(event.position().toPoint())
        self.viewport().setCursor(Qt.PointingHandCursor if over else Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        point = event.position().toPoint()
        index = self.indexAt(point)
        self.pressed_edit = (index.row() if event.button() == Qt.LeftButton and index.isValid()
                             and action_rect(self.visualRect(index)).contains(point) else -1)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        point = event.position().toPoint()
        index = self.indexAt(point)
        edit = (event.button() == Qt.LeftButton and index.isValid()
                and index.row() == getattr(self, "pressed_edit", -1)
                and action_rect(self.visualRect(index)).contains(point))
        self.pressed_edit = -1
        super().mouseReleaseEvent(event)
        if edit:
            self.modify.emit(index.row())


class EditSentence(QDialog):
    def __init__(self, parent, model, index):
        super().__init__(parent)
        self.model = model
        self.index = index
        self.cue = model.cues[index]
        self.setWindowTitle(f"修改第 {index+1} 条字幕")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)
        layout.addWidget(QLabel(f"第 {index+1} 条字幕"))
        self.text = QPlainTextEdit(self.cue.text)
        self.text.setAccessibleName("本句字幕")
        self.text.setTabChangesFocus(True)
        self.text.setMinimumHeight(100)
        layout.addWidget(self.text)
        fields = QHBoxLayout()
        layout.addLayout(fields)
        self.start = QLineEdit(stamp(self.cue.start))
        self.end = QLineEdit(stamp(self.cue.end))
        self.speaker = QLineEdit(self.cue.speaker)
        self.speaker.setPlaceholderText("可选")
        for title, field in (("开始时间", self.start), ("结束时间", self.end), ("说话人", self.speaker)):
            column = QVBoxLayout()
            fields.addLayout(column)
            column.addWidget(QLabel(title))
            field.setAccessibleName(title)
            column.addWidget(field)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color:#B02E3F;")
        layout.addWidget(self.error)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        footer.addStretch()
        footer.addWidget(Button("取消", "close", self.reject, "flat"))
        self.save = Button("保存本句", "save", self.commit, "main")
        footer.addWidget(self.save)
        self.setStyleSheet("""
            QDialog {background:white;}
            QLabel {color:#20344D;}
            QPlainTextEdit,QLineEdit {background:#F7F9FD;color:#142A44;border:1px solid #CBD8EA;
                border-radius:8px;padding:8px;selection-background-color:#1666CE;selection-color:white;}
            QPlainTextEdit:focus,QLineEdit:focus {border:1px solid #176CD2;}
        """)
        self.text.setFocus()
        self.text.selectAll()
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.commit)

    def commit(self):
        try:
            value = replace(self.cue, start=parse_time(self.start.text()), end=parse_time(self.end.text()),
                            text=self.text.toPlainText().strip(), speaker=self.speaker.text().strip())
            if len(value.speaker)>20 or len(value.speaker.splitlines())>1:
                raise ValueError("说话人名称请使用 20 字以内的单行文字")
            if value != self.cue:
                self.model.apply(self.index, 1, [value])
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.accept()
