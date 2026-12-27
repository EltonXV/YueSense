import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

desktop = all(importlib.util.find_spec(m) for m in ("PySide6", "av"))
if desktop:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QMimeData, QPointF, QSettings, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QApplication, QFileDialog
    from src.desktop.app import Window
    from src.desktop.service import convert, Cancelled


@unittest.skipUnless(desktop, "Install desktop dependencies")
class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.wav = self.root / "测试 样例.wav"
        with wave.open(str(self.wav), "wb") as f:
            f.setparams((2, 2, 44100, 0, "NONE", ""))
            f.writeframes(bytes([0, 1, 0, 1]) * 44100)
        self.w = Window(settings=QSettings(str(self.root/"prefs.ini"), QSettings.IniFormat))
        self.w.setAttribute(Qt.WA_DontShowOnScreen)
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        if self.w.job:
            self.w.stop_job()
            self.wait_job()
        self.w.editor.document().setModified(False)
        self.w.close()
        self.app.processEvents()

    def wait_job(self):
        deadline = time.monotonic()+30
        while self.w.job and time.monotonic()<deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.w.job, self.w.notice.text())

    def test_drop_seek_edit_export(self):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(self.wav))])
        event = QDropEvent(QPointF(120,120),Qt.CopyAction,mime,Qt.LeftButton,Qt.NoModifier)
        self.w.dropEvent(event)
        self.wait_job()
        self.assertEqual(self.w.clip.title,self.wav.name)
        with wave.open(str(self.w.clip.path)) as f:
            self.assertEqual(f.getparams()[:3], (1,2,16000))
        self.w.seek(0.5)
        self.assertAlmostEqual(self.w.wave.fraction,0.5,places=2)
        self.w.editor.insertPlainText("你好呀")
        self.assertTrue(self.w.copy.isEnabled())
        with patch.object(self.w, "confirm", return_value=False):
            self.w.clear_clip()
        self.assertIsNotNone(self.w.clip)
        for ext in ("txt","json"):
            dest = self.root / ("结果."+ext)
            with patch.object(QFileDialog,"getSaveFileName",return_value=(str(dest),ext)):
                self.w.save.click()
            value = dest.read_text(encoding="utf-8")
            self.assertEqual(value if ext=="txt" else json.loads(value)["cantonese"],"你好呀")
        self.w.clear_clip()
        self.assertIsNone(self.w.clip)

    def test_cancel_or_failure_preserves_clip(self):
        self.w.import_audio(self.wav)
        self.wait_job()
        original = self.w.clip
        broken = self.root/"invalid.wav"
        broken.write_bytes(b"invalid")
        self.w.import_audio(broken)
        self.wait_job()
        self.assertIs(self.w.clip,original)
        self.assertIn("解码", self.w.notice.text())
        self.w.import_audio(self.wav)
        self.w.cancel.click()
        self.wait_job()
        self.assertIs(self.w.clip,original)
        self.assertIn("取消",self.w.notice.text())

    def test_recording_completion_uses_local_clip(self):
        self.w.record_path = Path(self.w.workspace.name)/"recording.wav"
        self.w.record_path.write_bytes(self.wav.read_bytes())
        self.w.finish_recording(True)
        self.wait_job()
        self.assertTrue(self.w.clip.title.startswith("录音"))

    @unittest.skipUnless(Path("data/cv21/dev/cv21-40695175.wav").exists(), "Requires local CV21")
    def test_real_transcription(self):
        if not self.w.runtime.ready("q8_0"):
            self.skipTest("Requires local runtime")
        self.w.import_audio(Path("data/cv21/dev/cv21-40695175.wav"))
        self.wait_job()
        self.w.start.click()
        self.assertTrue(self.w.working.isVisible())
        self.wait_job()
        self.assertIn("我都好想", self.w.editor.toPlainText())
        self.assertEqual(self.w.metadata["vad"], "balanced")
        self.assertIn("我都好想", self.w.metadata["original_segments"][0]["text"])

    def test_pause_and_cancel(self):
        self.w.import_audio(self.wav)
        self.wait_job()
        if not self.w.runtime.ready(self.w.key):
            self.skipTest("Requires local runtime")
        self.w.start.click()
        self.w.pause_job.click()
        self.assertTrue(self.w.job.paused)
        self.w.pause_job.click()
        self.assertFalse(self.w.job.paused)
        self.w.pause_job.click()
        self.w.cancel.click()
        self.wait_job()
        self.assertIn("取消", self.w.notice.text())
