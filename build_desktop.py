"""Windows onedir distribution. Run from the project root in .venv-desktop."""
from pathlib import Path
import argparse
import os
from importlib.metadata import distribution
import subprocess
import sys

from PySide6.QtWidgets import QApplication
from src.desktop.widgets import mark
from src.desktop.app import main as desktop_entry  # Fail before packaging on import errors.

parser = argparse.ArgumentParser()
parser.add_argument("--distpath", type=Path, default=Path("dist"))
parser.add_argument("--weights", type=Path, default=Path("models/yuesense-cv21"))
parser.add_argument("--console", action="store_true", help="Collect startup errors on stderr")
parser.add_argument("--neural", action="store_true", help="Include offline VAD, diarization and Cantonese alignment")
parser.add_argument("--local-comparison", action="store_true",
                    help="Local research only: include V1/V3/V4 Q8 and V1 Q5")
options = parser.parse_args()
if options.local_comparison:
    options.neural = True
    from hashlib import file_digest
    from src.desktop.service import RECOMMENDED_MODEL
    options.weights = Path("models") / ("yuesense-subtitle-" + RECOMMENDED_MODEL)
    with (options.weights / "q8_0.bin").open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != "d6e47a2d62a953c3ec887292acd3c13c8be464a989644ad3122a8ec9b4dfce0e":
            raise ValueError("Unverified daily model. Review long-recording regressions before changing the pin.")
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
if options.local_comparison:
    from src.desktop.service import VERSIONS
    for version in VERSIONS:
        folder = Path("models") / ("yuesense-subtitle-" + version)
        args += ["--add-data", f"{(folder/'q8_0.bin').resolve()};{folder}"]
    args += ["--add-data", f"{Path('runs/gz-v4-local/source.json').resolve()};licenses/v4"]
for filename in (("q5_0.bin",) if options.local_comparison else ("q8_0.bin", "q5_0.bin")):
    args += ["--add-data", f"{(options.weights/filename).resolve()};{models}"]
if options.weights != models:
    args += ["--add-data", f"{Path('reports/asr/subtitle-mix.md').resolve()};licenses"]
if options.neural:
    from src.asr.neural import FILES
    assets = Path("models/scene-tools")
    args += ["--collect-data","opencc","--collect-binaries","onnxruntime"]
    for filename in FILES:
        args += ["--add-data", f"{(assets/filename).resolve()};{assets}"]
    args += ["--add-data", f"{Path('reports/asr/scene-models.md').resolve()};licenses"]
for path in files:
    args += ["--add-data", f"{path.resolve()};{path.parent}"]
subprocess.run([sys.executable, "-m", "PyInstaller", *args, "desktop_main.py"], check=True, env=env)
print("Created", out / "YueSense.exe")
