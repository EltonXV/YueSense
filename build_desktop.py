"""Windows onedir distribution. Run from the project root in .venv-desktop."""
from pathlib import Path
import subprocess
import sys

from PySide6.QtWidgets import QApplication
from src.desktop.widgets import mark

app = QApplication([])
icon = Path("build/YueSense.ico")
icon.parent.mkdir(exist_ok=True)
if not mark().save(str(icon), "ICO"):
    raise RuntimeError("Cannot write application icon")

name = "YueSense"
out = Path("dist") / name
if out.exists():
    raise FileExistsError("Move the previous dist/YueSense folder before building again.")
tools = Path("build/whisper-v1.8.2")
models = Path("models/yuesense-cv21")
files = [tools / n for n in ("whisper-cli.exe", "whisper.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll")]
files.extend(tools.glob("*LICENSE.txt"))
files.extend(models / n for n in ("q8_0.bin", "q5_0.bin"))
args = ["--name", name, "--onedir", "--windowed", "--icon", str(icon.resolve()),
        "--specpath", "build", "--log-level", "WARN", "--collect-all", "av"]
for path in files:
    args += ["--add-data", f"{path.resolve()};{path.parent}"]
subprocess.run([sys.executable, "-m", "PyInstaller", *args, "desktop_main.py"], check=True)
print("Created", out / "YueSense.exe")
