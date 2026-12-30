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

    def test_q8_version_selection(self):
        from src.desktop.service import Runtime
        from src.desktop.view import Preferences
        runtime = Runtime(self.root)
        runtime.exe.parent.mkdir(parents=True)
        runtime.exe.touch()
        for key in ("v1", "v3", "v4"):
            path = self.root / "models" / ("yuesense-subtitle-" + key) / "q8_0.bin"
            path.parent.mkdir(parents=True)
            path.touch()
            self.assertEqual(runtime.model(key), path)
        self.w.runtime = runtime
        self.w.key = "v1"

        def choose(dialog):
            combo = dialog.models
            self.assertEqual([combo.itemData(i) for i in range(combo.count())], ["v1", "v3", "v4"])
            combo.setCurrentIndex(combo.findData("v4"))
            return 1

        with patch.object(Preferences, "exec", choose):
            self.w.settings_dialog()
        self.assertEqual(self.w.key, "v4")
        self.assertEqual(self.w.prefs.value("modelVersion"), "v4")
        self.assertIn("V4 Q8", self.w.state.text())
        runtime.model("v4").unlink()
        reopened = Window(runtime=runtime, settings=self.w.prefs)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.key, "v1")

    def wait_job(self):
        deadline = time.monotonic()+30
        while self.w.job and time.monotonic()<deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.w.job, self.w.notice.text())

    @unittest.skipUnless(Path("data/cv21/dev/cv21-40695175.wav").is_file(), "Requires local dev audio")
    def test_subtitle_workflow(self):
        sample = Path("data/cv21/dev/cv21-40695175.wav").resolve()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(sample), "")), \
                patch("src.desktop.app.Studio.exec", return_value=0) as opened:
            self.w.subtitle_import.click()
            self.wait_job()
            opened.assert_called_once()
            draft = self.w.subtitles
            self.assertTrue(draft.cues)
            self.w.subtitle_btn.click()
            self.assertEqual(opened.call_count, 2)
            self.assertIs(self.w.subtitles, draft)
            self.assertIsNone(self.w.job)

    def test_manual_text_without_audio(self):
        self.assertFalse(self.w.editor.isReadOnly())
        self.w.edit.click()
        self.w.editor.insertPlainText("手动校对")
        self.assertTrue(self.w.undo.isEnabled())
        self.w.undo.click()
        self.assertEqual(self.w.editor.toPlainText(), "")
        self.assertTrue(self.w.redo.isEnabled())
        self.w.redo.click()
        with patch.object(QApplication, "clipboard") as clipboard:
            self.w.copy.click()
            clipboard.return_value.setText.assert_called_once_with("手动校对")
        path = self.root / "手动.txt"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "txt")):
            self.w.save.click()
        self.assertEqual(path.read_text(encoding="utf-8"), "手动校对")

    def test_find_wrap_and_preserve_undo(self):
        w = self.w
        w.editor.insertPlainText("廣州去香港，再返廣州")
        count = w.editor.document().availableUndoSteps()
        w.search_btn.click()
        bar = w.search_bar
        bar.query.setText("廣州")
        bar.jump()
        self.assertEqual(w.editor.textCursor().selectionStart(), 0)
        bar.jump()
        self.assertEqual(w.editor.textCursor().selectionStart(), 8)
        bar.jump(True)
        self.assertEqual(w.editor.textCursor().selectionStart(), 0)
        bar.query.setText("澳門")
        bar.jump()
        self.assertEqual(bar.feedback.text(), "未找到")
        bar.dismiss()
        self.assertTrue(bar.isHidden())
        self.assertEqual(w.editor.document().availableUndoSteps(), count)
        w.editor.undo()
        self.assertEqual(w.editor.toPlainText(), "")

    def test_keyboard_wave_clamps(self):
        from PySide6.QtTest import QTest
        wave = self.w.wave
        wave.duration_ms = 20000
        values = []
        wave.seek.connect(values.append)
        for pos, key in ((0, Qt.Key_Left), (.5, Qt.Key_Right), (.9, Qt.Key_Right)):
            wave.fraction = pos
            QTest.keyClick(wave, key)
        self.assertEqual(values, [0, .75, 1])

    def test_header_actions_busy_and_small_layout(self):
        w = self.w
        w.resize(760,620)
        self.app.processEvents()
        self.assertTrue(w.browse.isVisible())
        self.assertTrue(w.mic.isVisible())
        self.assertLess(w.browse.geometry().right(), w.subtitle_import.geometry().left())
        self.assertGreater(w.editor.viewport().height(), 90)
        with patch.object(w, "busy", return_value=True):
            w.refresh()
            for btn in (w.settings_btn, w.mic):
                self.assertFalse(btn.isEnabled())
        w.refresh()

    def test_settings_stepper(self):
        from src.desktop.view import Preferences
        self.w.cores = 2
        dialog = Preferences(self.w)
        dialog.threads.setValue(1)
        self.assertFalse(dialog.less.isEnabled())
        dialog.more.click()
        self.assertEqual(dialog.threads.value(), 2)
        self.assertFalse(dialog.more.isEnabled())
        dialog.less.click()
        self.assertEqual(dialog.threads.value(), 1)
        dialog.reject()

    def test_live_correction_keeps_selection_and_export(self):
        self.w.begin_live(None)
        self.assertFalse(self.w.editor.isReadOnly())
        self.w.live.feed(bytes(32000))
        self.w.live.decoder.segments = [dict(start_ms=0,end_ms=500,text="今田"),
                                        dict(start_ms=500,end_ms=1000,text="好热")]
        self.w.live_caption("今田", True, 1.)
        self.w.editor.selectAll()
        self.w.editor.insertPlainText("今日")
        self.w.editor.selectAll()
        self.w.live_caption("好热", True, 1.)
        self.assertEqual(self.w.editor.textCursor().selectedText(), "今日")
        self.w.stop_live(False)
        self.wait_live()
        self.assertEqual(self.w.editor.toPlainText(), "今日好热")
        path = self.root/"校对.json"
        with patch.object(QFileDialog,"getSaveFileName",return_value=(str(path),"json")):
            self.w.save.click()
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["cantonese"], "今日好热")
        self.assertEqual(data["original_segments"][0]["text"], "今田")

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

    def test_confirmation_protects_text_by_default(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtTest import QTest
        from src.desktop.view import Confirmation

        self.w.editor.setPlainText("未导出的文本")
        self.w.editor.document().setModified(True)
        seen = []
        def choose(command):
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, Confirmation):
                seen.append((dialog.keep.text(), dialog.action.text(), dialog.keep.isDefault()))
                if command == "discard":
                    dialog.action.click()
                elif command == "close":
                    dialog.close()
                else:
                    QTest.keyClick(dialog, command)
            elif dialog:
                dialog.reject()

        for command in (Qt.Key_Return, Qt.Key_Escape, "close", "discard"):
            QTimer.singleShot(5, lambda c=command: choose(c))
            self.assertEqual(self.w.confirm(), command == "discard")
        self.assertEqual(seen, [("继续编辑", "放弃文本", True)]*4)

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
        w = self.w
        with patch("src.desktop.live.make_recognizer") as factory:
            w.begin_live(None)
            self.assertTrue(w.captions.isChecked())
            w.captions.click()
            self.assertFalse(w.captions.isChecked())
            w.live.feed(b"\x12\x01"*16000)
            w.live_finish.click()
            self.wait_live()
            factory.return_value.assert_not_called()
        self.assertTrue(w.clip.title.startswith("录音"))
        self.assertEqual(w.clip.duration, 1)
        self.assertFalse(w.metadata["live"])
        self.assertEqual(w.editor.toPlainText(), "")
        self.assertTrue(w.start.isEnabled())
        self.assertTrue(w.subtitle_btn.isEnabled())
        w.begin_live(None)
        self.assertTrue(w.captions.isChecked())
        w.live_cancel.click()
        self.wait_live()

    def test_caption_toggle_keeps_pcm_and_absolute_offsets(self):
        w = self.w
        w.vad = "off"
        first, gap, last = b"\x01\x02"*8000,b"\x02\x03"*16000,b"\x03\x04"*8000
        with patch("src.desktop.live.make_recognizer") as factory:
            factory.return_value.side_effect = [["你好"],["多謝"]]
            w.begin_live(None)
            w.live.feed(first)
            w.captions.click()
            w.live.feed(gap)
            self.assertEqual(w.interim.text(),"仅录音")
            w.captions.click()
            w.live.feed(last)
            w.live_finish.click()
            self.wait_live()
            self.assertEqual(factory.return_value.call_count,2)
        with wave.open(str(w.clip.path)) as audio:
            self.assertEqual(audio.readframes(32000),first+gap+last)
        self.assertEqual(w.editor.toPlainText(),"你好多謝")
        self.assertEqual([(s["start_ms"],s["end_ms"]) for s in w.metadata["original_segments"]],
                         [(0,500),(1500,2000)])
        self.assertTrue(w.metadata["partial_captions"])
        with patch.object(w, "recognize") as run:
            w.open_studio()
            run.assert_called_once_with(subtitles=True)

    def test_failed_decoder_does_not_stop_recording(self):
        w = self.w
        w.vad = "off"
        with patch("src.desktop.live.make_recognizer") as factory:
            factory.return_value.side_effect = RuntimeError("decoder failed")
            w.begin_live(None)
            w.live.feed(b"\x01\x02"*16000)
            deadline = time.monotonic()+3
            while w.captions.isEnabled() and time.monotonic()<deadline:
                self.app.processEvents()
                time.sleep(.01)
            self.assertFalse(w.captions.isEnabled())
            self.assertFalse(w.captions.isChecked())
            w.live.feed(bytes(32000))
            w.live_finish.click()
            self.wait_live()
            self.assertEqual(w.clip.duration,2)
            self.assertTrue(w.metadata["partial_captions"])

    def test_no_model_allows_audio_only(self):
        w = self.w
        with patch.object(type(w.runtime),"ready",return_value=False):
            w.begin_live(None)
            self.assertFalse(w.captions.isEnabled())
            self.assertFalse(w.captions.isChecked())
            w.live.feed(bytes(16000))
            w.live_finish.click()
            self.wait_live()
            self.assertEqual(w.clip.duration,.5)
            self.assertFalse(w.start.isEnabled())

    def test_silent_recording_kept_for_playback(self):
        w = self.w
        w.begin_live(None)
        w.live.feed(bytes(32000))
        w.live_finish.click()
        self.wait_live()
        self.assertEqual(w.clip.duration,1)
        self.assertFalse(w.metadata["original_segments"])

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

    def wait_live(self):
        deadline = time.monotonic()+30
        while self.w.live and time.monotonic()<deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.w.live)

    def test_live_cancel_preserves_original(self):
        self.w.import_audio(self.wav)
        self.wait_job()
        original = self.w.clip
        self.w.editor.insertPlainText("未保存")
        with patch.object(self.w, "confirm", return_value=True):
            self.w.begin_live(None)
        self.w.live.feed(bytes(32000))
        self.w.live_cancel.click()
        self.wait_live()
        self.assertIs(self.w.clip, original)
        self.assertEqual(self.w.editor.toPlainText(), "未保存")
        self.assertTrue(self.w.editor.document().isModified())

    def test_live_input_preview_finalize_and_export(self):
        from PySide6.QtMultimedia import QAudio, QAudioFormat
        from unittest.mock import Mock
        device = Mock()
        device.isFormatSupported.return_value = False
        fmt = QAudioFormat()
        fmt.setSampleRate(48000)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.Int16)
        device.preferredFormat.return_value = fmt
        source = Mock()
        source.error.return_value = QAudio.NoError
        source.start.return_value.readAll.side_effect = [b"\x01\x02"*96000, b"\x01\x02"*9600]
        self.w.vad = "off"
        with patch("src.desktop.live.QAudioSource", return_value=source), patch(
                "src.desktop.live.make_recognizer", return_value=Mock(side_effect=[["暂时"], ["完成"]])):
            self.w.begin_live(device)
            self.w.live.timer.stop()
            self.w.live.read()
            deadline = time.monotonic()+3
            while self.w.interim.text() != "暂时" and time.monotonic()<deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertEqual(self.w.interim.text(), "暂时")
            self.assertEqual(self.w.editor.toPlainText(), "")
            self.w.live_finish.click()
            self.wait_live()
        source.stop.assert_called_once()
        self.assertEqual(self.w.editor.toPlainText(), "完成")
        self.assertAlmostEqual(self.w.clip.duration, 1.1)
        self.assertEqual(self.w.metadata["original_segments"][0]["end_ms"], 1100)
        dest = self.root/"live.json"
        with patch.object(QFileDialog,"getSaveFileName",return_value=(str(dest),"json")):
            self.w.save.click()
        result = json.loads(dest.read_text(encoding="utf-8"))
        self.assertTrue(result["live"])
        self.assertEqual(result["cantonese"], "完成")

    def test_live_queue_coalesces_previews(self):
        from src.desktop.live import Decoder
        from src.asr.streaming import Window
        decoder = Decoder(self.w.runtime, "q8_0", 1)
        for n in range(20):
            decoder.submit(Window(0, bytes(n*2), False))
        self.assertEqual(len(decoder.queue), 1)
        self.assertEqual(decoder.queue[0].end, 19)
        decoder.submit(Window(0, bytes(60), True))
        decoder.submit(Window(30, bytes(60), True))
        self.assertEqual([p.end for p in decoder.queue], [30, 60])
