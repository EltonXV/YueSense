import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import wave

from src.asr.long_audio import LIMIT, OVERLAP, RATE, Segmented, regions, windows, join_nearby
from src.asr.analyze import analyze, edits
from src.cli import parser


class LongAudioTests(unittest.TestCase):
    def test_context_keeps_caption_pauses(self):
        from src.asr.long_audio import context_windows
        spans = [(RATE, 5*RATE), (5*RATE+RATE//4, 9*RATE)]
        speech = []
        actual = list(context_windows(spans, [], 20*RATE, speech))
        self.assertEqual(actual, [(RATE, 9*RATE)])
        self.assertEqual(speech, [(1000,5000), (5250,9000)])

    def test_quiet_hangover_does_not_bridge_utterances(self):
        from src.asr.long_audio import context_windows
        spans = [(0, 4*RATE), (5*RATE, 5*RATE+9600), (6*RATE, 10*RATE)]
        speech = []
        actual = list(context_windows(spans, [(5*RATE,6*RATE)], 20*RATE, speech))
        self.assertEqual(actual, [spans[0],(5*RATE,10*RATE)])
        self.assertEqual(speech, [(0,4000),(6000,10000)])

    def test_short_tail_preserved_without_crossing_quiet(self):
        from src.asr.long_audio import context_windows
        spans = [(0, 4*RATE), (5*RATE, 5*RATE+9600), (6*RATE, 10*RATE)]
        actual = list(context_windows(spans, [(5*RATE+8000,6*RATE+6400)], 20*RATE, []))
        self.assertEqual(actual, [(0,spans[1][1]),spans[2]])
        self.assertEqual(list(context_windows([], [], 20*RATE, [])), [])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.audio = self.root / "粤语.wav"

    def create(self, samples):
        with wave.open(str(self.audio), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", ""))
            f.writeframes(bytes(2*samples))

    def test_speech_boundaries(self):
        flags = [1]*5 + [0]*8 + [1]*6 + [0]*25 + [1]*5
        self.assertEqual(list(regions(flags, 49*480)), [(0, 27*480), (36*480, 49*480)])
        self.assertEqual(list(regions([0]*8+[1]*2, 4800)), [])
        self.assertEqual(list(join_nearby([(0, 8000), (12000, 48000)], 50000)), [(0, 50000)])
        self.assertEqual(list(join_nearby([(0, 4000), (15000, 48000)], 50000)),
                         [(0, 4000), (15000, 50000)])
        spans = list(windows([(0, LIMIT*3+1)]))
        self.assertEqual(spans[-1][1], LIMIT*3+1)
        self.assertTrue(all(0 < end-start <= LIMIT for start, end in spans))
        for a, b in zip(spans, spans[1:]):
            self.assertEqual(a[1]-b[0], OVERLAP)

    @unittest.skipUnless(importlib.util.find_spec("webrtcvad"), "requires WebRTC")
    def test_pause_context_only_in_balanced_long_audio(self):
        from unittest.mock import patch
        from src.asr.long_audio import plan
        flags = [True]*100 + [False]*24 + [True]*100 + [False]*276
        with wave.open(str(self.audio),"wb") as f:
            f.setparams((1,2,RATE,0,"NONE",""))
            f.writeframes(b"\x80\x00"*480*224 + bytes(480*2*276))
        for mode, expected in (("balanced",1),("strict",2)):
            with wave.open(str(self.audio)) as f, patch("webrtcvad.Vad.is_speech",side_effect=flags):
                speech = []
                spans = plan(f,mode,lambda:None,lambda *_:None,speech)
                self.assertEqual(len(spans),expected)
                self.assertEqual(len(speech),2)

    @unittest.skipUnless(importlib.util.find_spec("webrtcvad"), "requires WebRTC")
    def test_real_vad_silence_and_padding(self):
        self.create(RATE*60+13)
        for mode in ("balanced", "strict"):
            self.assertEqual(Segmented(lambda _: self.fail("ASR called"), mode)(self.audio), [])

    @unittest.skipUnless(importlib.util.find_spec("webrtcvad"), "requires WebRTC")
    def test_short_clip_context(self):
        from unittest.mock import patch
        from src.asr.long_audio import plan
        self.create(6*RATE)
        def span(mode, flags):
            with wave.open(str(self.audio)) as source, patch("webrtcvad.Vad.is_speech", side_effect=flags):
                return plan(source, mode, lambda: None, lambda *_: None)
        flags = [False]*50 + [True]*100 + [False]*50
        self.assertEqual(span("balanced", flags), [(0, 6*RATE)])
        self.assertEqual(span("strict", flags), [(42*480, 158*480)])
        self.assertEqual(len(span("balanced", [True]*50 + [False]*100 + [True]*50)), 2)

    def test_equal_duration_files_do_not_share_results(self):
        self.create(RATE)
        other = self.root / "other.wav"
        other.write_bytes(self.audio.read_bytes())
        for cache in (None, {}):
            responses = iter(["第一句", "第二句"])
            engine = Segmented(lambda _: [next(responses)], "off", cache=cache)
            self.assertEqual(engine(self.audio), ["第一句"])
            self.assertEqual(engine(other), ["第二句"])

    def test_resume_and_stitch(self):
        self.create(40*RATE)
        calls = []
        cache = {}
        def recognize(path):
            with wave.open(str(path)) as s:
                calls.append(s.getnframes())
            return ["今日天氣" if len(calls)==1 else "天氣好好"]
        def cancel():
            if cache:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            Segmented(recognize, "off", cache=cache, check=cancel)(self.audio)
        engine = Segmented(recognize, "off", cache=cache)
        self.assertEqual(engine(self.audio), ["今日天氣", "好好"])
        self.assertEqual(calls, [LIMIT, 12*RATE+OVERLAP])
        self.assertEqual(engine.segments[1]["start_ms"], 27400)
        self.assertEqual(engine.segments[1]["end_ms"], 40000)

    def test_preserve_repeated_speech(self):
        from unittest.mock import patch
        self.create(RATE*5)
        with patch("src.asr.long_audio.plan", return_value=[(0, RATE), (RATE*3, RATE*4)]):
            self.assertEqual(Segmented(lambda _: ["你好"])(self.audio), ["你好", "你好"])

    def test_analysis(self):
        self.assertEqual(list(edits("ab","ba")), [("substitution","b","a"),("substitution","a","b")])
        ref = {k: dict(text=t, speaker="A", duration=2) for k,t in zip("abc", ["你好","行",""])}
        pred = {k: dict(asr_text=t, model_version="m") for k,t in zip("abc", ["你","走","呀"])}
        out = self.root/"report"
        with self.assertRaises(ValueError):
            analyze(ref, {"x": pred["a"]}, out, partial=True, linguistic=False)
        result = analyze(ref, pred, out, linguistic=False)
        self.assertEqual(result["edits"], dict(substitution=1, deletion=1, insertion=1))
        self.assertEqual(result["silence_false_positives"], 1)
        self.assertEqual(json.loads((out/"summary.json").read_text(encoding="utf-8")),result)
        self.assertEqual(parser().parse_args(["analyze","ref","pred","--out","dir"]).split,"dev")

    @unittest.skipUnless(importlib.util.find_spec("ToJyutping") and importlib.util.find_spec("opencc"), "analysis extras")
    def test_language_categories(self):
        from src.asr.analyze import classifier
        classify = classifier()
        self.assertEqual(classify("聽","听"),"script")
        self.assertEqual(classify("新","身"),"possible_homophone")
        self.assertEqual(classify("A","B"),"other")
