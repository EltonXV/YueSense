import json
from pathlib import Path
import tempfile
import unittest
import wave

from src.asr.train import prepare


class TrainingInputs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.manifest = Path(folder.name) / "manifest.jsonl"
        rows = [dict(id=s, speaker=s, session=s, split=s, audio=s+".wav", duration=1, text="試音")
                for s in ("train", "dev", "test")]
        self.manifest.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")

    def audio(self, split, sample, rate=16000):
        with wave.open(str(self.manifest.with_name(split+".wav")), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", ""))
            stream.writeframes(bytes([sample, 0]) * rate)

    def test_no_test_audio_access(self):
        self.audio("train", 1)
        self.assertFalse(prepare(self.manifest, smoke=True)[1])
        self.audio("dev", 2)
        train, dev = prepare(self.manifest)
        self.assertEqual([row["id"] for row in train], ["train"])
        self.assertEqual(list(dev), ["dev"])

    def test_copy_with_other_filename(self):
        self.audio("train", 1)
        self.audio("dev", 1)
        with self.assertRaisesRegex(ValueError, "Identical audio"):
            prepare(self.manifest)

    def test_reject_invalid_speech(self):
        for value, rate in [(0, 16000), (1, 8000)]:
            self.audio("train", value, rate)
            with self.assertRaises(ValueError):
                prepare(self.manifest, smoke=True)
