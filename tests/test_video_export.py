import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.subtitles import Cue

available = all(importlib.util.find_spec(name) for name in ("av", "imageio_ffmpeg"))
if available:
    import av
    from src.desktop.video_export import burn_video, encoder
    from src.desktop.service import Cancelled, Clip


@unittest.skipUnless(available, "Requires desktop video dependencies")
class VideoExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "字幕 [测试], '2026"
        self.folder.mkdir()
        backup = patch("src.desktop.projects.backups",return_value=self.folder/"backups")
        backup.start()
        self.addCleanup(backup.stop)
        self.src = self.folder / "原片.mp4"
        self.dest = self.folder / "成片.mp4"
        self.cues = (Cue(400, 1400, "今日好天，去邊度食飯？", "S1"),)
        self.progress = []

    def create(self, size="512x288"):
        subprocess.run([encoder(), "-nostdin", "-loglevel", "error",
                        "-f", "lavfi", "-i", f"color=c=black:s={size}:d=2:r=10",
                        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=2",
                        "-c:v", "libx264", "-c:a", "aac", str(self.src)], check=True)

    def export(self, cancelled=lambda: False):
        return burn_video(self.src, self.dest, self.cues, 2000,
                          lambda _, p: self.progress.append(p), cancelled)

    def check_frames(self, shape):
        with av.open(str(self.dest)) as video:
            self.assertEqual(video.streams.audio[0].codec_context.name, "aac")
            self.assertEqual(video.streams.video[0].codec_context.name, "h264")
            self.assertFalse(video.streams.subtitles)
            self.assertAlmostEqual(video.duration / av.time_base, 2, delta=.1)
            frames = list(video.decode(video=0))
            self.assertEqual(len(frames), 20)
            self.assertEqual((frames[0].width, frames[0].height), shape)
            for i, frame in enumerate(frames):
                self.assertEqual(max(bytes(frame.planes[0])) > 110, 4 <= i < 14, i)

    def test_burn_timing_and_audio(self):
        self.create()
        original = self.src.read_bytes()
        self.assertEqual(self.export(), self.dest)
        self.check_frames((512,288))
        self.assertEqual(original, self.src.read_bytes())
        self.assertEqual(self.progress[-1],100)
        self.assertEqual(sorted(self.progress), self.progress)

    def test_cancel_no_clobber_or_temps(self):
        self.create()
        self.dest.write_bytes(b"previous")
        with self.assertRaises(Cancelled):
            self.export(lambda: bool(self.progress))
        self.assertEqual(self.dest.read_bytes(), b"previous")
        self.assertEqual(set(self.folder.iterdir()), {self.src, self.dest})
        self.dest = self.src
        with self.assertRaisesRegex(ValueError, "原视频"):
            self.export()

    def test_broken_source(self):
        self.src.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.dest.exists())

    @unittest.skipUnless(importlib.util.find_spec("PySide6"), "Requires Qt")
    def test_studio_portrait_edited_text(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QFileDialog
        from PySide6.QtCore import Qt
        from src.desktop.studio import Studio, CueTable
        self.create("288x512")
        app = QApplication.instance() or QApplication([])
        model = CueTable(self.cues, 2000)
        studio = Studio(None, Clip(self.src,self.src.name,2,[.1],self.src), model)
        studio.setAttribute(Qt.WA_DontShowOnScreen)
        self.addCleanup(studio.close)
        studio.show()
        app.processEvents()
        self.assertTrue(studio.video_button.isVisible())
        model.setData(model.index(0,3), "修改後嘅字幕")
        studio.names.setChecked(True)
        self.assertEqual(studio.export_cues()[0].text, "【S1】修改後嘅字幕")
        with patch.object(QFileDialog,"getSaveFileName",return_value=(str(self.dest.with_suffix("")),"")):
            studio.video_button.click()
        self.assertIn("已导出",studio.note.text())
        self.assertNotEqual(model.saved,model.cues)
        self.check_frames((288,512))

    @unittest.skipUnless(importlib.util.find_spec("PySide6"), "Requires Qt")
    def test_sentence_sidebar(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtTest import QTest
        from src.desktop.studio import Studio, CueTable
        from src.desktop.sentences import action_rect, EditSentence
        self.create()
        app = QApplication.instance() or QApplication([])
        original = self.cues + (Cue(1500,1900,"第二句","S2"),)
        model = CueTable(original, 2000)
        studio = Studio(None, Clip(self.src,self.src.name,2,[.1],self.src), model)
        studio.setAttribute(Qt.WA_DontShowOnScreen)
        self.addCleanup(studio.close)
        studio.show()
        table = studio.table
        studio.jump(model.index(1,3))
        for _ in range(100):
            QTest.qWait(20)
            if studio.player.position() == 1500 and studio.video.image is not None:
                break
        self.assertEqual(studio.player.position(),1500)
        self.assertIsNotNone(studio.video.image)
        self.assertGreater(table.mapTo(studio,table.rect().topLeft()).x(),
                           studio.video.mapTo(studio,studio.video.rect().topRight()).x())
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualRect(model.index(0,3)).center())
        self.assertEqual(studio.player.position(),400)
        self.assertEqual(studio.caption.text(),"【S1】今日好天，去邊度食飯？")
        def save():
            dialog = app.activeModalWidget()
            if isinstance(dialog, EditSentence):
                dialog.text.setPlainText("改好第二句")
                dialog.save.click()
        QTimer.singleShot(50, save)
        QTest.mouseClick(table.viewport(), Qt.LeftButton,
                         pos=action_rect(table.visualRect(model.index(1,3))).center())
        self.assertEqual(model.cues, (original[0],Cue(1500,1900,"改好第二句","S2")))
        self.assertEqual(studio.caption.text(),"【S2】改好第二句")
        self.assertEqual(studio.export_cues()[1].text,"改好第二句")
        studio.undo.click()
        self.assertEqual(model.cues,original)
        dialog = EditSentence(studio,model,1)
        dialog.start.setText("00:00:00.500")
        dialog.commit()
        self.assertTrue(dialog.error.text())
        self.assertEqual(model.cues,original)
        dialog.reject()
