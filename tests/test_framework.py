import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from src.asr import WhisperCpp, segments_from_json
from src.asr.metrics import evaluate
from src.cli import parser, run
from src.dataset import join_targets, read_rows, select_split, training_pairs
from src.pipeline import YueSense
from src.rewrite import LocalRewriter

DATA = Path(__file__).resolve().parents[1] / "examples" / "v1"


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.manifest = read_rows(DATA / "manifest.jsonl", "manifest")

    def write(self, rows):
        path = self.folder / "inputs.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        return path

    def test_only_reviewed_train(self):
        targets = join_targets(self.manifest, DATA / "targets.jsonl")
        pairs = list(training_pairs(self.manifest, targets))
        self.assertEqual(pairs, [{"id": "t1", "text": "我聽日唔使返工", "chinese": "我明天不用上班。"}])

    def test_duplicate_and_leaks(self):
        train = self.manifest["t1"]
        dev = self.manifest["d1"]
        for field in ("id", "speaker", "session", "audio"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                read_rows(self.write([train, {**dev, field: train[field]}]), "manifest")

    def test_bad_targets(self):
        for key, reviewed in [("x", True), ("t1", "false")]:
            with self.assertRaises(ValueError):
                join_targets(self.manifest, self.write([{"id": key, "reviewed": reviewed, "chinese": "好"}]))

    def test_score_and_missing_predictions(self):
        subset = select_split(self.manifest, "dev")
        predictions = read_rows(DATA / "asr.jsonl", "predictions")
        self.assertEqual(evaluate(subset, predictions)["cer"], 0.2)
        predictions["d2"]["asr_text"] = "啊"
        result = evaluate(subset, predictions)
        self.assertEqual((result["cer"], result["silence_false_positives"]), (0.4, 1))
        del predictions["d2"]
        with self.assertRaises(ValueError):
            evaluate(subset, predictions)

    def test_no_overwrite(self):
        out = self.folder / "export.jsonl"
        args = parser().parse_args(["pairs", str(DATA / "manifest.jsonl"),
                                    str(DATA / "targets.jsonl"), "--out", str(out)])
        self.assertEqual(run(args)["count"], 1)
        with self.assertRaises(FileExistsError):
            run(args)

    def test_wav_and_cli_adapter(self):
        model = self.folder / "stub.bin"
        model.touch()
        audio = self.folder / "測試.wav"
        asr = WhisperCpp(model)
        with patch("src.asr.subprocess.run") as call:
            def fake_cli(command, **kwargs):
                path = Path(kwargs["cwd"], command[command.index("-of") + 1]).with_suffix(".json")
                segment = {"text": " 你好", "offsets": {"from": 0, "to": 1}}
                path.write_text(json.dumps({"transcription": [segment]}), encoding="utf-8")
                return Mock(returncode=0)
            call.side_effect = fake_cli
            for rate, value in [(8000, 1), (16000, 0), (16000, 1)]:
                with wave.open(str(audio), "wb") as stream:
                    stream.setparams((1, 2, rate, 0, "NONE", ""))
                    stream.writeframes(bytes([value, 0]) * rate)
                if rate == 8000:
                    with self.assertRaises(ValueError):
                        asr(audio)
                else:
                    self.assertEqual(asr(audio), ["你好"] if value else [])
            call.assert_called_once()


class Pipeline(unittest.TestCase):
    def test_modes_share_results(self):
        asr = Mock(return_value=["我聽日", "", "唔使返工"])
        rewrite = Mock(side_effect={"我聽日": "我明天", "唔使返工": "不用上班。"}.get)
        pipeline = YueSense(asr, rewrite)
        a = pipeline.transcribe("a.wav")
        rewrite.assert_not_called()
        b = pipeline.transcribe("a.wav", "chinese")
        self.assertEqual(pipeline.transcribe("a.wav", "both"), {**a, **b})
        self.assertEqual(b, {"chinese": "我明天不用上班。"})
        self.assertEqual(asr.call_count, 3)

    def test_missing_converter_and_silence(self):
        converter = LocalRewriter(DATA / "missing")
        self.assertEqual(converter.rewrite(" "), "")
        with self.assertRaises(FileNotFoundError):
            converter.rewrite("佢")
        pipeline = YueSense(lambda _: [], converter.rewrite)
        self.assertEqual(pipeline.transcribe("silent.wav", "both"), {"cantonese": "", "chinese": ""})
        with self.assertRaises(ValueError):
            YueSense(lambda _: []).transcribe("a.wav", "both")

    def test_order_and_exact_duplicates(self):
        decoded = {"transcription": [{"text": "係", "offsets": {"from": -1007280, "to": 30000}},
                                     {"text": "呀"}]}
        self.assertEqual(list(segments_from_json(decoded, timestamps=False)), ["係", "呀"])
        first = {"offsets": {"from": 0, "to": 2}, "text": "好"}
        second = {"offsets": {"from": 2, "to": 4}, "text": "好"}
        self.assertEqual(list(segments_from_json({"transcription": [second, first, first]})), ["好", "好"])
