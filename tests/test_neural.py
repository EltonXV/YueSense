import unittest
import numpy as np
from pathlib import Path
from src.asr.neural import ctc_path, decode_plan, identify, runs, vad_bounds
from src.asr.long_audio import RATE, looping
from src.asr.wsyue_local import EXTRA, BLIND, SELECTION, HOLDOUT
from src.subtitles import Cue, generate, merge, split, validate


class NeuralTests(unittest.TestCase):
    def test_ctc_repeated_symbol_needs_blank(self):
        probs = np.array([[0,5],[5,0],[0,5]],dtype=np.float32)
        self.assertEqual(ctc_path(probs,[1,1]),[(0,1),(2,3)])
        self.assertEqual(ctc_path(probs[:2],[1,1]),[])
        self.assertEqual(ctc_path(probs,[]),[])

    def test_ctc_skips_blanks_between_different_chars(self):
        probs = np.eye(3,dtype=np.float32)[[0,1,1,2,0]]
        self.assertEqual(ctc_path(probs,[1,2]),[(1,3),(3,4)])

    def test_silero_hysteresis_and_short_turns(self):
        self.assertEqual(vad_bounds([0,.9,.8,0],2048),[])
        flags = [.6,.4,.35]+[0]*9+[.8]*5
        self.assertEqual(vad_bounds(flags,8500),[(0,1536),(6144,8500)])
        self.assertEqual(list(runs([])),[])

    def test_diarization_cluster_exclusion(self):
        v = np.array([1.,0.])
        centers = []
        self.assertEqual(identify(centers,v,set()),0)
        self.assertEqual(identify(centers,v,set()),0)
        self.assertEqual(identify(centers,v,{0}),1)

    def test_speaker_boundary_and_long_pause(self):
        turns = [(0,19000,"S1"),(19030,40000,"S2")]
        blocks = decode_plan([(0,40*RATE)],40*RATE,turns)
        self.assertEqual(blocks[0][1],blocks[1][0])
        self.assertEqual(blocks[0][1],19015*16)
        self.assertEqual(decode_plan([],40*RATE,turns),[])
        self.assertEqual(len(decode_plan([(0,RATE),(RATE*3,RATE*4)],RATE*5,[])),2)

    def test_anchor_preserves_cantonese_and_short_reply(self):
        seg = dict(start_ms=0,end_ms=3800,text="早晨，係！",
                   marks=[(0,450,"S1"),(1,800,"S1"),(3,2500,"S2")])
        cues = generate([seg],3800,speech=[(240,1150),(2270,2820)])
        self.assertEqual([c.text for c in cues],["早晨，","係！"])
        self.assertEqual([c.speaker for c in cues],["S1","S2"])
        self.assertLess(cues[0].end,cues[1].start)
        self.assertEqual(merge(*cues).speaker,"待定")
        self.assertTrue(all(c.speaker=="S1" for c in split(cues[0],500)))
        self.assertEqual(generate([seg],3800,edited="我改咗")[0].text,"我改咗")

    def test_outside_anchor_falls_back(self):
        seg = dict(start_ms=0,end_ms=3000,text="你好",marks=[(0,9000,"S1")])
        self.assertEqual(generate([seg],3000),[Cue(0,3000,"你好")])

    def test_partition_unique(self):
        ids = [k for split in (EXTRA, BLIND, SELECTION, HOLDOUT) for batch in split.values() for k in batch]
        self.assertEqual(len(ids),len(set(ids)))

    def test_punctuation_loop(self):
        self.assertTrue(looping("好好嘞啊？"*9))
        self.assertFalse(looping("係？係！係，唔錯。"))

    def test_settle_only_across_speech(self):
        from src.subtitles import settle
        a,b = Cue(0,500,"你","S1"),Cue(700,1800,"好","S1")
        self.assertEqual(settle([a,b],[(0,1800)]),[Cue(0,1800,"你好","S1")])
        self.assertEqual(settle([a,b],[(0,500),(700,1800)]),[a,b])
        c = Cue(700,1800,"好","S2")
        self.assertEqual(len(settle([a,c],[(0,1800)])),2)

    def test_second_retry_replaces_only_complete_turns(self):
        from src.asr.long_audio import Segmented
        from unittest.mock import Mock
        import tempfile
        import wave
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"speech.wav"
            with wave.open(str(path),"wb") as f:
                f.setparams((1,2,RATE,0,"NONE",""))
                f.writeframes(bytes(RATE*2*9))
            backend = Mock()
            backend.plan.return_value = [(0,RATE*9)]
            backend.align.return_value = []
            answers = iter(["嘅"*80, "嘅"*50, "你好", "一", "二", "三"])
            result = Segmented(lambda _: [next(answers)],neural=backend)(path)
            self.assertEqual(result,["一","二","三"])
            self.assertEqual(backend.align.call_count,3)

    def test_force_path_does_not_change_script(self):
        text = "今次試 OpenAI，得唔得？"
        marks = [(i,i*200+150,"S1") for i,c in enumerate(text) if c.isalnum()]
        parts = generate([dict(start_ms=0,end_ms=4000,text=text,marks=marks)],4000)
        self.assertEqual("".join(c.text for c in parts),text)
        validate(parts,4000)
