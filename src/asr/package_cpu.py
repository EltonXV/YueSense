"""Build a local Windows CPU-only package. No dataset, training state or Python runtime."""
import argparse
import json
from pathlib import Path
import zipfile

from .export import digest

# Pass the path as data, not code. Temporary ASCII names avoid Windows native argv encoding issues.
LAUNCHER = r"""@echo off
setlocal DisableDelayedExpansion
set "YUE_INPUT=%~f1"
pushd "%~dp0" || exit /b 1
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; if (!$env:YUE_INPUT) { Write-Host 'Drag a 16kHz mono PCM16 WAV file onto YueSense.cmd'; exit 1 }; $audio=Get-Item -LiteralPath $env:YUE_INPUT; if ($audio.Extension -ine '.wav') {throw 'Expected a WAV file'}; $id='clip-'+[guid]::NewGuid().ToString('N'); $tmp=$id+'.wav'; $result=$id+'.txt'; try { Copy-Item -LiteralPath $audio.FullName -Destination $tmp; & .\whisper-cli.exe -m model.bin -l zh -t 6 -ng -nf -nt -bs 1 -bo 1 -f $tmp -otxt -of $id; if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $result)) { throw 'Transcription failed' }; Write-Host ('Saved '+(Resolve-Path -LiteralPath $result).Path) } finally { if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp } }"
set "YUE_CODE=%ERRORLEVEL%"
popd
if not "%YUE_CODE%"=="0" pause
exit /b %YUE_CODE%
"""


def package(tools, models, precision, dest):
    info = json.loads((models / "export.json").read_text(encoding="utf-8"))
    model = models / (precision + ".bin")
    if digest(model) != info["artifacts"][model.name]["sha256"]:
        raise ValueError("Model checksum does not match export.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for item in ["whisper-cli.exe", "whisper.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll",
                     "whisper.cpp-LICENSE.txt", "ggml-LICENSE.txt", "whisper-LICENSE.txt"]:
            archive.write(tools / item, item)
        archive.write(model, "model.bin")
        archive.writestr("YueSense.cmd", LAUNCHER.replace("\n", "\r\n"))
        archive.writestr("使用说明.txt", (
            f"YueSense CV21 · {precision} · Windows x64 · CPU 6 线程\n"
            "先将整个 ZIP 解压到可写目录。将一个 16 kHz 单声道 PCM16 WAV 拖到 YueSense.cmd 上。\n"
            "程序会在解压目录内生成 clip-编号.txt。文件编号每次不同，原录音保持不变。\n"
            "识别仅在本机运行。此包输出粤语原文，不含标准中文转换器。建议用短句，静音可能产生误识别。\n"
            "需 Windows PowerShell 和兼容的 CPU。缺少运行库时请安装 Microsoft Visual C++ x64 运行库。\n"
            "底座 openai/whisper-base，LoRA 使用 Common Voice 21.0 yue 朗读训练集微调。\n"
            "镜像 https://huggingface.co/datasets/ming030890/common_voice_21_0_yue\n"
            "本地评测包，公开发布前请核查数据与权重许可。\n"
            "推理引擎 https://github.com/ggml-org/whisper.cpp/releases/tag/v1.8.2\n"
            f"model.bin SHA256 {digest(model)}\n").encode("utf-8-sig"))
    print(dest, dest.stat().st_size, digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("precision", choices=["q5_0", "q8_0"])
    parser.add_argument("--tools", type=Path, default=Path("build/whisper-v1.8.2"))
    parser.add_argument("--models", type=Path, default=Path("models/yuesense-cv21"))
    args = parser.parse_args()
    package(args.tools, args.models, args.precision, Path(f"dist/YueSense-{args.precision}-win64.zip"))
