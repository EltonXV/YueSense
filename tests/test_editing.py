import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
import time

available = all(importlib.util.find_spec(name) for name in ("av","PySide6"))
if available:
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtCore import Qt, QSettings, QPoint, QEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog
    from src.desktop.app import Window
    from src.desktop.service import Clip
    from src.desktop.studio import Studio, CueTable
    from src.desktop.projects import read_project
    from src.desktop.caption_style import Style, styled_ass
    from src.subtitles import Cue


@unittest.skipUnless(available,"Requires desktop")
class EditingTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/"源文件.wav"
        with wave.open(str(self.path),"wb") as out:
            out.setparams((1,2,16000,0,"NONE",""))
            out.writeframes(bytes(32000*4))
        self.m = CueTable([Cue(500,1500,"你好","S1"),Cue(2000,3000,"好呀")],4000)
        self.w = Studio(None,Clip(self.path,self.path.name,4,[.1],source=self.path),self.m)
        self.w.setAttribute(Qt.WA_DontShowOnScreen)
        backup = patch("src.desktop.projects.backups",return_value=self.root/"备份")
        backup.start()
        self.addCleanup(backup.stop)
        self.addCleanup(QTest.qWait,150)
        self.addCleanup(self.app.sendPostedEvents,None,QEvent.DeferredDelete)
        self.addCleanup(self.w.deleteLater)
        self.addCleanup(self.w.close)
        self.w.show()
        self.app.processEvents()

    def test_track_drag_boundaries(self):
        t=self.w.track
        def drag(a,b):
            QTest.mousePress(t,Qt.LeftButton,pos=QPoint(t.pixel(a),46))
            QTest.mouseRelease(t,Qt.LeftButton,pos=QPoint(t.pixel(b),46))
        drag(1490,2700)
        self.assertEqual(self.m.cues[0].end,2000)
        self.w.undo.click()
        self.assertEqual(self.m.cues[0].end,1500)
        drag(1000,1600)
        self.assertEqual(self.m.cues[0],Cue(1000,2000,"你好","S1"))
        t.zoom(.5)
        self.assertEqual(t.span,2000)
        self.w.position(3900)
        self.assertGreater(t.offset,0)

    def test_project_and_reopen(self):
        self.m.setData(self.m.index(1,3),"確認")
        self.m.style=Style(bold=True,size=70,color="#FFDD66",position=8)
        self.m.scores[self.m.cues[0]]=(.42,.3)
        self.w.names.setChecked(True)
        self.w.seek(2300)
        self.w.backup()
        dest=self.root/"字幕.yuesense"
        with patch.object(QFileDialog,"getSaveFileName",return_value=(str(dest),"")):
            self.w.save_project.click()
        data=read_project(dest)
        self.assertEqual(data["cues"],self.m.cues)
        self.assertEqual(data["style"],self.m.style)
        self.assertEqual(data["past"][-1][0][1].text,"好呀")
        self.assertEqual(read_project(self.m.backup_path)["position"],2300)
        self.assertIn("&H0066DDFF",styled_ass(self.m.cues,4000,self.m.style))
        w=Window(settings=QSettings(str(self.root/"ui.ini"),QSettings.IniFormat))
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        with patch.object(Studio,"exec",return_value=0) as opened:
            w.import_audio(dest)
            for _ in range(200):
                self.app.processEvents()
                time.sleep(.025)
                if not w.job:
                    break
            self.assertEqual(opened.call_count,1,w.notice.text())
            self.assertEqual(w.subtitles.cues,self.m.cues)
            self.assertEqual(w.subtitles.style,self.m.style)
            self.assertTrue(w.subtitles.show_names)
            self.assertEqual(w.subtitles.scores,self.m.scores)

    def test_invalid_project(self):
        p=self.root/"bad.yuesense"
        p.write_text('{"format":"invalid"}')
        with self.assertRaises(ValueError):
            read_project(p)

    def test_retry_and_low_score(self):
        from src.desktop.retry import Candidates
        from src.asr.confidence import token_scores, cue_scores
        tokens = [{"p":0.2,"text":"你"},{"p":0.9,"text":"好"},{"p":0.01,"text":"<|endoftext|>"}]
        score = token_scores({"transcription":[{"tokens":tokens}]})
        self.assertEqual(score,(.55,.2))
        self.m.scores = cue_scores(self.m.cues,[dict(start_ms=2000,end_ms=3000,token_score=score)])
        self.w.low.click()
        self.assertEqual(self.w.ms,2000)
        old = self.m.cues
        dialog = Candidates(self.w,1,[("v1","好啊",(.8,.6))])
        dialog.adopt("好啊",(.8,.6))
        self.assertEqual(self.m.cues,(old[0],Cue(2000,3000,"好啊")))
        self.w.undo.click()
        self.assertEqual(self.m.cues,old)
        self.assertEqual(self.m.scores[self.m.cues[1]],score)

    def test_recording_save_as(self):
        self.w.clip.source = None
        path = self.root/"录音.yuesense"
        with patch("src.desktop.view.confirm_action",return_value=True), patch.object(
                QFileDialog,"getSaveFileName",return_value=(str(path),"")):
            self.w.save_project.click()
        recording=read_project(path)["source"]
        self.assertNotEqual(recording,self.path)
        self.assertEqual(recording.read_bytes(),self.path.read_bytes())

    def test_style_controls(self):
        from src.desktop.caption_style import StyleEditor
        from PySide6.QtWidgets import QSpinBox
        dialog = StyleEditor(self.w)
        for name, control in dialog.controls.items():
            spin = dialog.spins[name]
            self.assertEqual(spin.buttonSymbols(),QSpinBox.NoButtons)
            control.slider.setValue(spin.minimum())
            self.assertFalse(control.less.isEnabled())
            control.more.click()
            self.assertEqual(spin.value(),spin.minimum()+1)
            self.assertEqual(getattr(self.w.video.style,name),spin.value())
            spin.setValue(spin.maximum())
            self.assertFalse(control.more.isEnabled())
            control.less.click()
            self.assertEqual(control.slider.value(),spin.maximum()-1)
        dialog.reject()

    def test_style_preview_and_cancel(self):
        from src.desktop.caption_style import StyleEditor
        dialog = StyleEditor(self.w)
        dialog.spins["size"].setValue(79)
        self.assertEqual(self.w.video.style.size,79)
        self.assertEqual(self.m.style.size,56)
        dialog.load_preset(3)
        self.assertTrue(self.w.video.style.bold)
        dialog.reject()
        self.assertEqual(self.w.video.style,self.m.style)
