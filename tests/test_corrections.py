import importlib.util
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from src.corrections import suggest


class SuggestionTests(unittest.TestCase):
    def test_adjacent_and_repeated(self):
        text = "我系学生，你地去边？我唔知距讲咩，食左野。我系学生"
        result = text
        for item in reversed(list(suggest(text))):
            self.assertEqual(text[item.start:item.end], item.original)
            result = result[:item.start] + item.choices[0] + result[item.end:]
        self.assertEqual(result, "我係学生，你哋去边？我唔知佢讲咩，食咗嘢。我係学生")

    def test_protected_contexts(self):
        for text in ("我系统正常，聯繫我，關係好。", "我地理好，距離同相距", "食野菜，去左边", "我係學生，你哋好", ""):
            self.assertFalse(list(suggest(text)), text)

    def test_multiple_choices(self):
        a,b = suggest("我系屋企，聽日去研究會")
        self.assertEqual(a.choices, ("喺", "係"))
        self.assertIn("研討會", b.choices)


desktop = all(importlib.util.find_spec(k) for k in ("PySide6","av"))
if desktop:
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QTextCursor
    from PySide6.QtWidgets import QApplication
    from src.desktop.app import Window
    from src.desktop.correction_review import Review, review_subtitles
    from src.desktop.studio import CueTable
    from src.subtitles import Cue


@unittest.skipUnless(desktop, "Desktop dependencies required")
class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.w = Window(settings=QSettings(str(Path(temp.name)/"test.ini"), QSettings.IniFormat))
        self.addCleanup(self.w.deleteLater)
        self.editor = self.w.editor

    def test_selection_unicode_undo(self):
        self.assertFalse(self.w.correct.isEnabled())
        text = "🙂我系學生\n我系屋企，你地呢"
        self.editor.setPlainText(text)
        self.w.update_suggestions()
        self.assertIn("3", self.w.correct.text())
        c = self.editor.textCursor()
        c.movePosition(QTextCursor.NextBlock)
        c.movePosition(QTextCursor.End,QTextCursor.KeepAnchor)
        self.editor.setTextCursor(c)
        def accept(dialog):
            dialog.options[0].click()
            dialog.options[0].click()
            dialog.apply.click()
            return dialog.result()
        with patch.object(Review,"exec",accept):
            self.w.correct.click()
        self.assertEqual(self.editor.toPlainText(),"🙂我系學生\n我喺屋企，你哋呢")
        self.editor.undo()
        self.assertEqual(self.editor.toPlainText(),text)
        self.editor.redo()
        self.assertIn("你哋",self.editor.toPlainText())

    def test_cancel_keep_and_no_match(self):
        self.editor.setPlainText("我系屋企")
        def cancel(dialog):
            dialog.options[1].click()
            dialog.keep.click()
            dialog.options[0].click()
            return 0
        with patch.object(Review,"exec",cancel):
            self.w.correct.click()
        self.assertEqual(self.editor.toPlainText(),"我系屋企")
        empty = Review(self.w,["我係學生"],"全文")
        self.assertTrue(empty.apply.isHidden())

    def test_cues_preserve_timing_and_speakers(self):
        from unittest.mock import Mock
        model = CueTable([Cue(0,900,"我系學生","S1"),Cue(960,1900,"你地好","S2")],2000)
        self.w.model = model
        self.w.note = Mock()
        original = model.cues
        def accept(dialog):
            dialog.choose(0)
            dialog.previous.click()
            dialog.keep.click()
            dialog.choose(0)
            return 1
        with patch.object(Review,"exec",accept):
            review_subtitles(self.w)
        self.assertEqual(model.cues[0], original[0])
        self.assertEqual(model.cues[1], Cue(960,1900,"你哋好","S2"))
        model.restore()
        self.assertEqual(model.cues, original)
