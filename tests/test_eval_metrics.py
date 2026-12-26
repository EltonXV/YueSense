import unittest

from src.asr.evaluate_test import alignment, scores


class TestEvaluation(unittest.TestCase):
    def test_edits(self):
        self.assertEqual(alignment("粤语", ""), (2, 0, 0, 2, 0))
        self.assertEqual(alignment("", "广州"), (2, 0, 0, 0, 2))
        self.assertEqual(alignment("今晚", "今日呀"), (2, 1, 1, 0, 1))
        self.assertEqual(alignment("ab", "ba"), (2, 0, 2, 0, 0))

    def test_micro(self):
        ref = {"a": {"text": "Ａ， 好！"}, "b": {"text": "聽日"}, "c": {"text": "你"}}
        pred = {key: {"asr_text": text, "model_version": "m"}
                for key, text in zip(ref, ("a好", "听日呀", ""))}
        row = scores(ref, pred)
        self.assertEqual(row["characters"], 5)
        self.assertEqual(row["empty"], 1)
        self.assertEqual(row["exact"], 1)
        self.assertAlmostEqual(row["accuracy"], 0.4)
        self.assertAlmostEqual(row["f1"], 0.6)
        self.assertAlmostEqual(row["sentence_accuracy"], 1/3)

    def test_insertions(self):
        ref = {"a": {"text": "你"}}
        pred = {"a": {"asr_text": "你好", "model_version": "m"}}
        row = scores(ref, pred)
        self.assertEqual(row["recall"], 1)
        self.assertEqual(row["precision"], 0.5)
        self.assertAlmostEqual(row["f1"], 2/3)
        with self.assertRaises(ValueError):
            scores(ref, {})
