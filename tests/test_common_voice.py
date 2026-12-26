import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import wave

from src.asr.common_voice import prepare_cv, verify
from src.asr.train import prepare
from src.asr.verify_cv21 import heldout


class CommonVoiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        (self.raw / "source.json").write_text('{"repo":"fixture","rev":"local"}')

    def test_verify_content_not_just_length(self):
        path = self.raw / "test.tsv"
        path.write_bytes(b"good")
        metadata = dict(size=4, blobId=hashlib.sha1(b"blob 4\0good").hexdigest())
        verify(path, metadata)
        path.write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            verify(path, metadata)

    def package(self, split, items, speaker):
        with (self.raw / f"{split}.tsv").open("w", encoding="utf-8", newline="") as f:
            table = csv.writer(f, delimiter="\t")
            table.writerow(["client_id", "path", "sentence"])
            with tarfile.open(self.raw / f"yue_{split}_0.tar", "w") as archive:
                for number, sentence in items:
                    name = f"common_voice_yue_{number}.mp3"
                    table.writerow([speaker, name, sentence])
                    data = io.BytesIO()
                    # libsndfile detects PCM from its header, irrespective of the fixture name.
                    with wave.open(data, "wb") as w:
                        w.setparams((1, 2, 8000, 0, "NONE", ""))
                        w.writeframes(bytes([number, 1]) * 8000)
                    member = tarfile.TarInfo(split + "/" + name)
                    member.size = data.tell()
                    data.seek(0)
                    archive.addfile(member, data)

    @unittest.skipUnless(importlib.util.find_spec("soundfile"), "ASR extras required")
    def test_heldout_and_quarantine(self):
        self.package("train", [(1, "試音"), (2, "你好！"), (3, "好呀")], "a")
        self.package("dev", [(4, "你好"), (5, "早晨")], "b")
        self.package("test", [(6, "好呀")], "c")
        prepare_cv(self.root, dev_size=1)
        train, selected = prepare(self.root / "fit.jsonl")
        self.assertEqual([r["text"] for r in train], ["試音"])
        self.assertFalse((self.root / "test").exists())
        remaining = heldout(self.root, 1)
        self.assertFalse(set(selected) & set(remaining))
        self.assertEqual(json.loads((self.root / "stats.json").read_text())["train"]["kept"], 1)
        self.package("test", [(6, "好呀")], "a")
        with self.assertRaisesRegex(ValueError, "speaker"):
            prepare_cv(self.root, dev_size=1)
