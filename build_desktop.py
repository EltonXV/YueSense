"""Windows onedir distribution. Run from the project root in .venv-desktop."""
from pathlib import Path
import argparse
import os
from importlib.metadata import distribution
import subprocess
import sys

from PySide6.QtWidgets import QApplication
from src.desktop.widgets import mark

parser = argparse.ArgumentParser()
parser.add_argument("--distpath", type=Path, default=Path("dist"))
parser.add_argument("--console", action="store_true", help="Collect startup errors on stderr")
options = parser.parse_args()
app = QApplication([])
icon = Path("build/YueSense.ico")
icon.parent.mkdir(exist_ok=True)
if not mark().save(str(icon), "ICO"):
    raise RuntimeError("Cannot write application icon")

name = "YueSense"
out = options.distpath / name
if out.exists():
    raise FileExistsError(f"{out} exists. Specify another --distpath.")
tools = Path("build/whisper-v1.8.2")
models = Path("models/yuesense-cv21")
files = [tools / n for n in ("whisper-cli.exe", "whisper.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll")]
files.extend(tools.glob("*LICENSE.txt"))
files.extend(models / n for n in ("q8_0.bin", "q5_0.bin"))
files.extend(models.glob("LICENSE-*.txt"))
args = ["--name", name, "--onedir", "--console" if options.console else "--windowed", "--icon", str(icon.resolve()),
        "--specpath", "build", "--log-level", "WARN", "--collect-all", "av"]
# WebRTC's Python < 3.8 fallback imports pkg_resources. Including that unused
# branch pulls in setuptools' runtime hook and a partial vendored backports.
args += ["--exclude-module", "pkg_resources", "--exclude-module", "setuptools"]
env = os.environ.copy()
conda_bin = Path(sys.base_prefix) / "Library/bin"
if conda_bin.is_dir():
    # Match the active interpreter's pyexpat.pyd, not the parent Conda install.
    env["PATH"] = str(conda_bin) + os.pathsep + env.get("PATH", "")
    for dll in ("libexpat.dll", "libcrypto-3-x64.dll", "libssl-3-x64.dll",
                "liblzma.dll", "libbz2.dll", "ffi-8.dll"):
        if (conda_bin / dll).is_file():
            args += ["--add-binary", f"{conda_bin / dll};."]
vad = distribution("webrtcvad-wheels")
license_path = next(vad.locate_file(p) for p in vad.files if p.name == "LICENSE")
args += ["--distpath", str(options.distpath.resolve()), "--add-data", f"{license_path};licenses/webrtcvad"]
for path in files:
    args += ["--add-data", f"{path.resolve()};{path.parent}"]
subprocess.run([sys.executable, "-m", "PyInstaller", *args, "desktop_main.py"], check=True, env=env)
print("Created", out / "YueSense.exe")
