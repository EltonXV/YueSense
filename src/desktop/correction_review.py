"""Review suggested spellings locally. Stage choices until explicit confirmation."""
from collections import defaultdict
from dataclasses import replace
from html import escape

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout

from ..corrections import suggest
from .widgets import Button


class Review(QDialog):
    def __init__(self, parent, texts, scope, selection=None):
        super().__init__(parent)
        self.setWindowTitle("纠错建议")
        self.setMinimumWidth(510)
        self.texts = texts
        self.items = [(row, hit) for row, text in enumerate(texts) for hit in suggest(text)
                      if not selection or selection[0] <= hit.start < hit.end <= selection[1]]
        self.chosen = {}
        self.pos = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        self.counter = QLabel(scope)
        self.counter.setStyleSheet("font-weight:600;color:#245285;")
        layout.addWidget(self.counter)
        self.preview = QLabel("未发现匹配的候选词，仍可手动校对。")
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet("background:#F1F5FB;padding:15px;border-radius:10px;font-size:17px;")
        layout.addWidget(self.preview)
        self.reason = QLabel("仅使用本地粤语词表和上下文规则，无法判断所有识别错误。")
        layout.addWidget(self.reason)
        self.scope = scope
        line = QHBoxLayout()
        layout.addLayout(line)
        self.keep = Button("保留原文", "arrow", lambda: self.choose(None))
        line.addWidget(self.keep)
        self.options = []
        for i in range(max((len(h.choices) for _, h in self.items), default=0)):
            btn = Button("", "pen", lambda checked=False, i=i: self.choose(i), "outline")
            self.options.append(btn)
            line.addWidget(btn)
        line.addStretch()
        self.status = QLabel()
        self.status.setStyleSheet("color:#315781;")
        layout.addWidget(self.status)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.previous = Button("上一处", "undo", lambda: self.move(-1), "flat")
        self.next = Button("下一处", "redo", lambda: self.move(1), "flat")
        self.apply = Button("应用修改", "pen", self.accept, "main")
        footer.addWidget(self.previous)
        footer.addWidget(self.next)
        footer.addStretch()
        footer.addWidget(Button("取消" if self.items else "关闭", "close", self.reject, "flat"))
        footer.addWidget(self.apply)
        for btn in self.findChildren(Button):
            btn.setAutoDefault(False)
        if self.items:
            self.move(0)
        else:
            for widget in (self.previous, self.next, self.keep, self.apply, self.status):
                widget.hide()

    def move(self, delta):
        self.pos += delta
        row, hit = self.items[self.pos]
        text = self.texts[row]
        where = f"第 {row+1} 条字幕" if len(self.texts)>1 else self.scope
        self.counter.setText(f"{where}     ·     建议 {self.pos+1} / {len(self.items)}")
        left = ("…" if hit.start>24 else "") + text[max(0,hit.start-24):hit.start]
        right = text[hit.end:hit.end+24] + ("…" if hit.end+24<len(text) else "")
        self.preview.setText(f'{escape(left)}<b style="color:#075ECB;text-decoration:underline">'
                             f'{escape(hit.original)}</b>{escape(right)}')
        self.reason.setText(hit.reason + "   ·   本地规则建议")
        for i, btn in enumerate(self.options):
            btn.setVisible(i < len(hit.choices))
            if i < len(hit.choices):
                btn.set_action(hit.choices[i], "pen")
        self.previous.setEnabled(self.pos > 0)
        self.next.setEnabled(self.pos+1 < len(self.items))
        selected = self.chosen.get(self.pos, hit.original)
        self.status.setText(f"当前保留「{selected}」   ·   已选 {len(self.chosen)} 处，点击应用后生效")
        self.apply.setEnabled(bool(self.chosen))
        self.apply.set_action(f"应用 {len(self.chosen)} 处", "pen")

    def choose(self, index):
        if index is None:
            self.chosen.pop(self.pos, None)
        else:
            self.chosen[self.pos] = self.items[self.pos][1].choices[index]
        self.move(int(self.pos+1 < len(self.items)))

    def changes(self):
        for pos in sorted(self.chosen, reverse=True):
            row, hit = self.items[pos]
            yield row, hit, self.chosen[pos]


def review_editor(window):
    editor = window.editor
    if window.busy() or editor.isReadOnly():
        return
    text = editor.toPlainText()
    cursor = editor.textCursor()
    selection = None
    if cursor.hasSelection():
        # QTextCursor uses UTF-16 code units, Python uses Unicode code points.
        raw = text.encode("utf-16-le")
        selection = tuple(len(raw[:i*2].decode("utf-16-le"))
                          for i in (cursor.selectionStart(), cursor.selectionEnd()))
    dialog = Review(window, [text], "选中文字" if selection else "转写全文", selection)
    try:
        if not dialog.exec() or not dialog.chosen:
            return
        if window.busy() or editor.isReadOnly() or editor.toPlainText() != text:
            window.message("转写内容已变化，请重新检查。", True)
            return
        offsets = {}
        last = units = 0
        for _, hit, _ in reversed(list(dialog.changes())):
            units += len(text[last:hit.start].encode("utf-16-le")) // 2
            offsets[hit.start] = units
            last = hit.start
        cursor.beginEditBlock()
        try:
            for _, hit, value in dialog.changes():
                cursor.setPosition(offsets[hit.start])
                cursor.setPosition(offsets[hit.start] + len(hit.original.encode("utf-16-le")) // 2,
                                   QTextCursor.KeepAnchor)
                cursor.insertText(value)
        finally:
            cursor.endEditBlock()
        editor.setTextCursor(cursor)
        editor.setFocus()
        window.message(f"已修改 {len(dialog.chosen)} 处，可按 Ctrl+Z 撤销")
    finally:
        dialog.deleteLater()


def review_subtitles(studio):
    studio.player.pause()
    model = studio.model
    cues = model.cues
    dialog = Review(studio, [c.text for c in cues], "字幕全文")
    try:
        if not dialog.exec() or not dialog.chosen:
            return
        if model.cues is not cues:
            studio.warn("字幕已变化，请重新检查。")
            return
        changes = defaultdict(list)
        for i, hit, value in dialog.changes():
            changes[i].append((hit, value))
        first, last = min(changes), max(changes)
        updated = list(cues[first:last+1])
        for i, edits in changes.items():
            text = cues[i].text
            for hit, value in edits:
                text = text[:hit.start] + value + text[hit.end:]
            updated[i-first] = replace(cues[i], text=text)
        model.apply(first, len(updated), updated)
        studio.note.setText(f"已修改 {len(dialog.chosen)} 处，时间和说话人保持不变。可撤销本次修改。")
    finally:
        dialog.deleteLater()
