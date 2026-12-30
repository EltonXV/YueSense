import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from src.asr.long_audio import LIMIT, OVERLAP, RATE, Segmented, windows
from src.asr.real_scenes import aggregate, reference, score
from src.asr.v51_mix import clean
from src.desktop.service import MODELS, RECOMMENDED_MODEL, Runtime
from src.subtitles import Cue, generate, render, validate


class RecordingRegression(unittest.TestCase):
    def test_default_is_independent_of_model_order_and_experimental_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Runtime(Path(tmp))
            runtime.exe.parent.mkdir(parents=True)
            runtime.exe.touch()
            for key in ("v1","v3","v4","v5","v51"):
                path = Path(tmp)/"models"/("yuesense-subtitle-"+key)/"q8_0.bin"
                path.parent.mkdir(parents=True)
                path.touch()
            self.assertEqual(RECOMMENDED_MODEL, "v1")
            self.assertFalse({"v5","v51"}.intersection(MODELS))
            with patch.dict(MODELS, dict(reversed(list(MODELS.items()))), clear=True):
                self.assertEqual(runtime.select_model(None), "v1")
                self.assertEqual(runtime.select_model("v51"), "v1")
                self.assertEqual(runtime.select_model("v3"), "v3")
                self.assertEqual(runtime.select_model("v4"), "v4")

    @unittest.skipUnless(Path("runs/real-scenes/v134long/details.json").is_file() and
                         Path("runs/real-scenes/v51reg/summary.json").is_file(), "Local Q8 replays required")
    def test_paired_desktop_artifacts(self):
        from src.asr.v51_report import verify_previous
        root = Path("runs/real-scenes")
        self.assertEqual(verify_previous(root/"v134long", root/"v51reg"),9)

    def test_training_only_spelling(self):
        self.assertEqual(clean("我唔繫，真系啊，系咪？"),"我唔係，真係啊，係咪？")
        self.assertEqual(clean("聯繫我，系統系列，關係"),"聯繫我，系統系列，關係")

    def test_two_hour_boundaries_and_tiny_tail(self):
        for end in (LIMIT-1,LIMIT,LIMIT+1,2*LIMIT,7200*RATE+1):
            spans = list(windows([(0,end)]))
            self.assertEqual((spans[0][0],spans[-1][1]),(0,end))
            self.assertTrue(all(2*RATE <= b-a <= LIMIT for a,b in spans))
            for (_,b),(c,d) in zip(spans,spans[1:]):
                self.assertEqual(b-c,OVERLAP)
                self.assertGreater(d,b)

    def test_pause_cut_does_not_remove_actual_repetition(self):
        spans = list(windows([(0,50*RATE)],[(24*RATE,26*RATE)]))
        self.assertEqual(spans,[(0,25*RATE),(25*RATE,50*RATE)])
        self.check_pipeline(spans,["係呀","係呀"],"係呀係呀")

    def test_overlap_joins_once_and_keeps_single_character_reply(self):
        spans = list(windows([(0,60*RATE)]))
        self.check_pipeline(spans,["我哋聽日","聽日見呀","呀"],"我哋聽日見呀呀")

    def check_pipeline(self,spans,answers,expected):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"input.wav"
            with wave.open(str(path),"wb") as f:
                f.setparams((1,2,RATE,0,"NONE",""))
                f.writeframes(bytes(2*spans[-1][1]))
            results = iter(answers)
            engine = Segmented(lambda _:[next(results)])
            with patch("src.asr.long_audio.plan",return_value=spans):
                engine(path)
            duration=spans[-1][1]//16
            cues=generate(engine.segments,duration)
            validate(cues,duration)
            saved=reference(render(cues,"srt",duration),duration)
            self.assertEqual(cues,saved)
            self.assertEqual("".join(c.text for c in saved),expected)

    def test_ctc_short_response_silence_and_hour_rollover(self):
        offset=3599000
        duration=offset+6200
        marks=[(0,offset+100,"S1"),(1,offset+550,"S1"),(2,offset+1100,"S2"),
               (3,offset+5400,"S1"),(4,offset+5900,"S1")]
        cues=generate([dict(start_ms=offset,end_ms=duration,text="係咪嗯好呀",marks=marks)],
                      duration,speech=[(offset,offset+1500),(offset+5200,duration)],
                      quiet=[(offset+1600,offset+5000)])
        self.assertEqual([(c.speaker,c.text) for c in cues],[("S1","係咪"),("S2","嗯"),("S1","好呀")])
        self.assertLessEqual(cues[1].end,offset+1600)
        self.assertGreaterEqual(cues[2].start,offset+5000)
        srt=render(cues,"srt",duration)
        self.assertIn("01:00:",srt)
        self.assertEqual([Cue(c.start,c.end,c.text) for c in cues],reference(srt,duration))

    def test_boundary_tolerance_and_micro_aggregation(self):
        ref=[Cue(500,1500,"好")]
        hit=score(ref,[Cue(200,1800,"好")])
        miss=score(ref,[Cue(199,1801,"好")])
        self.assertEqual(hit["hits"],2)
        self.assertEqual(miss["hits"],0)
        total=aggregate([hit,miss])
        self.assertEqual(total["boundary_f1"],.5)
        self.assertAlmostEqual(total["iou"],2000/3202)
