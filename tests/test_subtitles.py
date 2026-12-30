from pathlib import Path
import importlib.util
import os
import tempfile
import unittest
from unittest.mock import patch

from src.subtitles import (Cue, adaptive_duration, generate, merge, parse_time, reading_target,
                           render, split, stamp, validate)


class SubtitleTests(unittest.TestCase):
    def test_reading_weight_and_tail(self):
        self.assertEqual(reading_target("嗯！"),800)
        self.assertLess(reading_target("OK OK"),reading_target("我哋走啦"))
        self.assertLessEqual(reading_target("越"*200),5800)
        rows = adaptive_duration([Cue(1000,1560,"係","S1")],3000,[(950,1560)])
        self.assertEqual(rows,[Cue(1000,1800,"係","S1")])
        self.assertEqual(adaptive_duration([Cue(0,1000,"早晨","S1")],3000,
                                          [(0,1400)])[0].end,1160)

    def test_duration_respects_turns_and_clip_end(self):
        cues = [Cue(0,420,"係","S1"),Cue(420,680,"嗯","S2"),
                Cue(850,1000,"好","S1")]
        rows = adaptive_duration(cues,1000,[(0,1000)])
        validate(rows,1000)
        self.assertEqual(rows[0].end,420)
        self.assertEqual(rows[1].start,420)
        self.assertEqual(rows[2].end,1000)
        self.assertEqual([(c.text,c.speaker) for c in rows],
                         [(c.text,c.speaker) for c in cues])

    def test_duration_does_not_extend_into_silence(self):
        cues = [Cue(0,420,"早晨","S1"),Cue(2016,2400,"好","S2")]
        rows = adaptive_duration(cues,4000,[(0,2500)],[(480,2000)])
        self.assertEqual(rows[0].end,448)
        self.assertEqual(rows[1].start,2016)
        self.assertEqual(adaptive_duration([Cue(0,600,"係","S1")],2000,[],[(480,2000)])[0].end,600)

    def test_no_retiming_on_export(self):
        row = Cue(200,400,"嗯","S2")
        self.assertIn("00:00:00,200 --> 00:00:00,400",render([row],"srt",2000))
        self.assertEqual(adaptive_duration([],2000),[])

    def test_phrase_boundary_and_no_flash(self):
        text = "我想同你講下我哋今日要去邊度食飯同埋行街"
        rows = generate([dict(start_ms=0,end_ms=7600,text=text)],7600)
        self.assertEqual("".join(r.text for r in rows),text)
        self.assertTrue(any("我哋" in r.text for r in rows))
        self.assertTrue(all(r.end-r.start >= 800 for r in rows))
        self.assertEqual(generate([dict(start_ms=0,end_ms=9000,text="你好")],9000),
                         [Cue(0,9000,"你好")])

    def test_repeated_turns_and_silence(self):
        rows = generate([dict(start_ms=0,end_ms=10000,text="你好，朋友！你好，朋友！")],
                        10000,speech=[(100,4000),(5500,9800)])
        self.assertEqual(rows,[Cue(100,4000,"你好，朋友！"),Cue(5500,9800,"你好，朋友！")])

    def test_formats(self):
        rows = [Cue(123, 2200, "你好 & <朋友>"), Cue(3600123, 3602100, "第二句")]
        self.assertEqual(parse_time("01:00:00,123"), 3600123)
        self.assertEqual(parse_time("0:03.2"), 3200)
        self.assertEqual(stamp(3672001), "01:01:12.001")
        self.assertIn("00:00:00,123 --> 00:00:02,200", render(rows,"srt",4000000))
        vtt = render(rows,"vtt",4000000)
        self.assertTrue(vtt.startswith("WEBVTT\n\n1\n00:00:00.123"))
        self.assertIn("&lt;朋友&gt;",vtt)
        ass = render(rows,"ass",4000000)
        self.assertIn("0:00:00.12,0:00:02.20",ass)
        self.assertIn("1:00:00.12,1:00:02.10",ass)
        self.assertEqual(render(rows,"txt",4000000), "你好 & <朋友>\n第二句\n")
        with self.assertRaises(ValueError):
            parse_time("1:90")
        with self.assertRaises(ValueError):
            render([Cue(0,5,"啊")],"ass",100)

    def test_pause_overlap_and_corrections(self):
        segs = [dict(start_ms=0,end_ms=6000,text="你好，朋友"),
                dict(start_ms=5500,end_ms=7900,text="今田")]
        rows = generate(segs,8000,"你好，朋友今日")
        self.assertEqual(rows[0].end,5750)
        self.assertEqual(rows[1],Cue(5750,7900,"今日"))
        cues = generate(segs[:1],6000,speech=[(700,2500),(3400,5000)])
        self.assertEqual(cues,[Cue(700,2500,"你好，"), Cue(3400,5000,"朋友")])
        self.assertFalse(generate([],100))
        self.assertEqual(generate(segs,8000,""),[])

    def test_edit_and_validation(self):
        c = Cue(100,3300,"今日天氣好")
        a,b = split(c,1900)
        self.assertEqual(a.end,b.start)
        self.assertEqual(a.end,1900)
        self.assertEqual(merge(a,b),c)
        with self.assertRaises(ValueError):
            split(Cue(0,200,"好"),20)
        for cues in [[Cue(0,100,"")],[Cue(1,1,"无效")],[Cue(-1,2,"负")],
                     [Cue(0,9000,"越界")],[Cue(0,200,"甲"),Cue(100,300,"乙")]]:
            with self.assertRaises(ValueError):
                validate(cues,5000)

    def test_long_text(self):
        for n in range(1,71):
            text = ("早晨，你好！"*15)[:n]
            rows = generate([dict(start_ms=0,end_ms=27000,text=text)],27000)
            self.assertEqual("".join(c.text for c in rows),text)
            self.assertEqual(rows[-1].end,27000)


desktop = all(importlib.util.find_spec(m) for m in ("PySide6","av"))
if desktop:
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QFileDialog, QWidget
    from src.desktop.service import Clip
    from src.desktop.studio import CueTable, Studio


@unittest.skipUnless(desktop,"Install desktop dependencies")
class StudioTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = CueTable([Cue(500,2500,"今日天氣"),Cue(3000,5000,"我想出街")],6000)
        self.parent = QWidget()
        import wave
        path = self.root/"音频.wav"
        with wave.open(str(path),"wb") as f:
            f.setparams((1,2,16000,0,"NONE",""))
            f.writeframes(bytes(32000*6))
        self.w = Studio(self.parent,Clip(path,path.name,6,[0.1,0.3]),self.model)
        self.w.setAttribute(Qt.WA_DontShowOnScreen)
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        self.w.close()
        self.parent.close()
        self.app.processEvents()

    def test_seek_and_edit(self):
        w,m = self.w,self.model
        w.jump(m.index(1,3))
        self.assertEqual(w.ms,3000)
        self.assertEqual(w.caption.text(),"我想出街")
        w.position(2500)
        self.assertEqual(m.active,-1)
        self.assertFalse(m.setData(m.index(1,1),"00:00:02.000"))
        self.assertIn("重叠",w.note.text())
        self.assertTrue(m.setData(m.index(1,1),"00:00:02.700"))
        self.assertTrue(m.setData(m.index(1,3),"我想返屋企"))
        w.table.selectRow(1)
        w.position(3600)
        w.divide.click()
        self.assertEqual(len(m.cues),3)
        self.assertEqual(m.cues[1].end,3600)
        w.join.click()
        self.assertEqual(len(m.cues),2)
        self.assertEqual(m.cues[1].text,"我想返屋企")
        w.remove.click()
        self.assertEqual(len(m.cues),1)
        w.undo.click()
        self.assertEqual(len(m.cues),2)
        w.redo.click()
        self.assertEqual(len(m.cues),1)
        w.position(4200)
        w.add.click()
        self.assertEqual(m.cues[-1].start,4200)

    def test_export_reviewed_span(self):
        import io
        import json
        import wave
        import zipfile
        with wave.open(str(self.w.clip.path), "wb") as f:
            f.setparams((1,2,16000,0,"NONE",""))
            f.writeframes(bytes(16000) + b"\x01\x02"*32000 + bytes(112000))
        self.model.setData(self.model.index(0,3), "今日好天")
        self.w.table.selectRow(0)
        with patch("src.desktop.studio.confirm_action",return_value=True), \
             patch.object(QFileDialog,"getExistingDirectory",return_value=str(self.root)):
            self.w.review_button.click()
            self.w.review_button.click()
        self.assertIn("已保存",self.w.note.text())
        archive, = self.root.glob("*.zip")
        with zipfile.ZipFile(archive) as z:
            row = json.loads(z.read("review.json"))
            self.assertEqual(row["text"],"今日好天")
            self.assertIsNone(row["split"])
            with wave.open(io.BytesIO(z.read(row["audio"]))) as f:
                self.assertEqual(f.readframes(999999), b"\x01\x02"*32000)
        self.assertNotEqual(self.model.saved,self.model.cues)

    def test_export_speaker_toggle(self):
        self.assertTrue(self.model.setData(self.model.index(0,4),"S1"))
        self.assertEqual(self.model.data(self.model.index(0,4)),"S1")
        dest = self.root/"speaker.srt"
        with patch.object(QFileDialog,"getSaveFileName",return_value=(str(dest),"(*.srt)")):
            self.w.export_button.click()
            self.assertNotIn("【S1】",dest.read_text(encoding="utf8"))
            self.w.names.setChecked(True)
            self.w.export_button.click()
            self.assertIn("【S1】",dest.read_text(encoding="utf8"))
        self.assertEqual(self.model.cues[0].text,"今日天氣")

    def test_export(self):
        for ext in ("srt","vtt","txt","ass"):
            dest = self.root/("测试."+ext)
            with patch.object(QFileDialog,"getSaveFileName",return_value=(str(dest),"(*."+ext+")")):
                self.w.export_button.click()
            self.assertIn("我想出街",dest.read_text(encoding="utf-8"))
