from pathlib import Path
import tempfile
import unittest
import wave

from src.asr.long_audio import RATE, LIMIT, Segmented, display_spans, looping, windows
from src.asr.real_scenes import SCENES, aggregate, local_file, reference, score, summary
from src.asr.wsyue_local import intervals, HOLDOUT, SELECTION
from src.subtitles import Cue, generate


class SceneTests(unittest.TestCase):
    def test_stress_uses_frame_offsets(self):
        from src.asr.scene_stress import join
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"group").mkdir()
            with wave.open(str(root/"group/a.wav"),"wb") as f:
                f.setparams((1,2,16000,0,"NONE",""))
                f.writeframes(bytes(32000))
            (root/"group/a.srt").write_text("1\n00:00:00,100 --> 00:00:00,900\n喂",encoding="utf8")
            with patch("src.asr.real_scenes.ROOT",root):
                refs,duration,gaps = join([dict(scene="group",media="a.wav",srt="a.srt")]*3,
                                          root/"out.wav")
            self.assertEqual(duration,4350)
            self.assertEqual(gaps,[(1000,1400),(2400,3350)])
            self.assertEqual([c.start for c in refs],[100,1500,3450])

    def test_breaks_and_overlap_fallback(self):
        self.assertEqual(list(windows([(0,40*RATE)],[(20*RATE,21*RATE)])),
                         [(0,328000),(328000,40*RATE)])
        self.assertEqual(list(windows([(0,40*RATE)],[(20*RATE,20*RATE+1000)]))[0][1],LIMIT)
        spans = list(windows([(0,95*RATE)],[(25*RATE,26*RATE),(51*RATE,52*RATE)]))
        self.assertTrue(all(0 < b-a <= LIMIT for a,b in spans))
        self.assertEqual(spans[-1][1],95*RATE)

    def test_silence_keeps_short_answer(self):
        speech = list(display_spans([(0,RATE*5)],[(0,RATE),(RATE+3200,3*RATE)]))
        self.assertEqual(speech,[(940,1290),(2940,5000)])
        cues = generate([dict(start_ms=0,end_ms=5000,text="係，等陣先")],5000,speech=speech)
        self.assertEqual("".join(c.text for c in cues),"係，等陣先")
        self.assertLess(cues[0].end,1500)
        self.assertGreater(cues[1].start,2800)

    def test_single_reply_not_held_over_gap(self):
        cues = generate([dict(start_ms=0,end_ms=9000,text="嗯")],9000,
                        speech=[(100,400),(8000,8500)])
        self.assertEqual(cues,[Cue(8000,8650,"嗯")])

    def test_loop_limits(self):
        self.assertTrue(looping("佢話"+"好嘢"*15))
        self.assertTrue(looping("啊"*70))
        for text in ("嗯嗯嗯","好呀好呀好呀","唔好"*5,"1"*30):
            self.assertFalse(looping(text))

    def test_retry_cached_bounded_and_no_partial_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"a.wav"
            with wave.open(str(p),"wb") as f:
                f.setparams((1,2,RATE,0,"NONE",""))
                f.writeframes(b"\x80\x01"*RATE*8)
            from unittest.mock import patch
            texts = iter(["嘅"*45,"我哋今日","今日去邊"])
            partial = []
            engine = Segmented(lambda _: [next(texts)],partial=partial.append,cache={})
            with patch("src.asr.long_audio.plan",return_value=[(0,8*RATE)]):
                self.assertEqual(engine(p),["我哋今日","去邊"])
                self.assertEqual(partial,["我哋今日","去邊"])
                self.assertEqual(engine(p),["我哋今日","去邊"])
                failed = iter(["啊"*60,"啊"*40,"你好"])
                self.assertEqual(Segmented(lambda _: [next(failed)])(p),["啊"*60])

    def test_overlapping_reference_scoring(self):
        ref = [Cue(0,1500,"你好"),Cue(900,2400,"嗯")]
        metrics = score(ref,[Cue(0,2000,"你好")])
        self.assertEqual(metrics["missed_ms"],400)
        self.assertEqual(metrics["errors"],1)
        self.assertAlmostEqual(aggregate([metrics])["iou"],2000/2400)
        self.assertEqual(aggregate([score(ref,[])])["cer"],1)
        self.assertEqual(aggregate([score(ref,ref)])["boundary_f1"],1)

    def test_gate_requires_every_source(self):
        self.assertEqual(summary([])["recommended"],"v1")
        ref = [Cue(0,2000,"你好")]
        good,bad = score(ref,ref),score(ref,[Cue(0,1200,"你")])
        rows = [dict(scene=s,source=s+str(i),v1=bad,v3=good) for s in SCENES for i in range(2)]
        self.assertEqual(summary(rows)["recommended"],"v3")
        rows[0]["v3"] = bad
        self.assertEqual(summary(rows)["recommended"],"v1")
        self.assertFalse(summary(rows[1:])["coverage_complete"])

    def test_manifest_guards(self):
        self.assertFalse({k for a in SELECTION.values() for k in a} &
                         {k for a in HOLDOUT.values() for k in a})
        for name in ("../abc","https://host/file","D:\\clip",".."):
            with self.assertRaises(ValueError):
                local_file("film",name)
        with self.assertRaises(ValueError):
            reference("1\n00:00:00,000 --> 00:00:05,000\n錯",4000)

    def test_textgrid(self):
        raw = 'item [1]:\nname = "文本"\nintervals [1]:\nxmin = 0.2\nxmax = 1.003\ntext = "&喂*"'
        self.assertEqual(intervals(raw,1000),[Cue(200,1000,"喂")])
        with self.assertRaises(ValueError):
            intervals(raw,800)
