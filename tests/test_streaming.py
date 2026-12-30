import unittest

from src.asr.streaming import Stream, FRAME, RATE


class StreamingTests(unittest.TestCase):
    def test_fragmented_and_stop(self):
        parts = []
        engine = Stream(parts.append, "off")
        data = b"\x05\x00"*(RATE+17)
        for pos in range(0, len(data), 513):
            engine.feed(data[pos:pos+513])
        engine.finish()
        engine.finish()
        self.assertEqual([w.final for w in parts], [False, True])
        self.assertEqual(parts[-1].pcm, data)
        self.assertEqual(parts[-1].end, RATE+17)
        with self.assertRaises(ValueError):
            engine.feed(data)

    def test_pause_and_overlap(self):
        parts = []
        engine = Stream(parts.append, "off")
        engine.feed(bytes(RATE*2))
        self.assertFalse(parts)
        engine.feed(b"\x01\x00"*(RATE*14))
        engine.feed(bytes(RATE*2))
        engine.feed(b"\x02\x00"*(RATE//2))
        engine.finish()
        first, second, third = [p for p in parts if p.final]
        self.assertEqual(first.end-second.start, RATE//2)
        self.assertEqual(first.pcm[-RATE:], second.pcm[:RATE])
        self.assertGreater(third.start, second.end)
        self.assertEqual(third.end, RATE + RATE*14 + RATE + RATE//2)

    def test_long_replay_and_silence(self):
        seen = []
        stream = Stream(lambda w: seen.append(w.end) if w.final else None, "off")
        for _ in range(1800):
            stream.feed(b"\x01\x00"*RATE)
        stream.finish()
        self.assertEqual(seen[-1], RATE*1800)
        self.assertLess(len(stream.pending), FRAME*2)
        self.assertTrue(all(a < b for a,b in zip(seen, seen[1:])))

    def test_noise_rejected(self):
        stream = Stream(lambda _: self.fail("should not decode"), "off")
        stream.feed(b"\x01\x00"*(FRAME*3)+bytes(RATE*2))
        stream.finish()
