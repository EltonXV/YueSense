import argparse
from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from src.asr.experiment import learning_rate, options, report


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "manifest.jsonl"
        self.manifest.touch()

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "ASR extras required")
    def test_config_and_overrides(self):
        config = self.root / "args.yaml"
        config.write_text(f"manifest: {self.manifest.as_posix()}\nsmoke: true\nepochs: 4\n", encoding="utf-8")
        args = options(["--config", str(config), "--check-only", "--epochs", "2", "--no-smoke"])
        self.assertEqual(args.epochs, 2)
        self.assertFalse(args.smoke)
        self.assertEqual(args.manifest, self.manifest)
        for invalid in ("seed: 3.2", "epoch: 5", "schedule: bogus", "smoke: 'false'"):
            config.write_text(invalid, encoding="utf-8")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([str(self.manifest), "--check-only", "--config", str(config)])

    def test_protect_existing_output(self):
        args = [str(self.manifest), "--model", str(self.root), "--out", str(self.root)]
        for flag in ([], ["--resume"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(args + flag)
        (self.root / "last.pt").touch()
        self.assertTrue(options(args + ["--resume"]).resume)

    def test_learning_rate(self):
        args = argparse.Namespace(warmup_ratio=0.4, schedule="linear", lr=1)
        self.assertEqual([learning_rate(args, i, 5) for i in range(5)], [0.5, 1, 1, 2/3, 1/3])
        self.assertEqual(learning_rate(args, 0, 1), 1)

    def test_report_selects_lowest_cer(self):
        (self.root / "baseline.json").write_text('{"cer":0.4}')
        rows = [dict(epoch=i, step=i, loss=0.3, grad_norm=2, lr=0.1, peak_mib=42, dev=dict(cer=c))
                for i, c in enumerate([0.3, 0.21, 0.29], 1)]
        report(self.root, rows, "early_stopped", 5)
        self.assertIn("21.00%", (self.root / "report.md").read_text(encoding="utf-8"))
        self.assertEqual(json.loads((self.root / "metrics.json").read_text())["status"], "early_stopped")
