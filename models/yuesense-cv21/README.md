# YueSense CV21 粤语转写模型

基于 [OpenAI Whisper Base](https://huggingface.co/openai/whisper-base)，用 [Common Voice 21.0 粤语](https://huggingface.co/datasets/ming030890/common_voice_21_0_yue) 的 7,412 条训练录音做 LoRA 微调，合并第二轮第 928 步的适配器并转换为 whisper.cpp GGML。Q8_0 和 Q5_0 由合并模型量化得到。三个文件均可单独推理。

| 文件 | 大小 | 测试 CER |
|---|---:|---:|
| [q8_0.bin](q8_0.bin) | 77.98 MiB | 19.61% |
| [q5_0.bin](q5_0.bin) | 52.73 MiB | 20.62% |
| [f16.bin](f16.bin) | 141.10 MiB | 19.59% |

在仓库根目录执行，使用 [whisper.cpp v1.8.2](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.8.2) 和自己的 16 kHz 单声道 PCM16 WAV。可对照 [export.json](export.json) 中 artifacts 的 SHA-256 核验下载。

```powershell
git lfs pull --include="models/yuesense-cv21/q8_0.bin"
Get-FileHash models/yuesense-cv21/q8_0.bin -Algorithm SHA256
.\build\whisper-v1.8.2\whisper-cli.exe -m models/yuesense-cv21/q8_0.bin -f sample.wav -l zh -nt -nf -bs 1 -bo 1
```

输出为粤语转录，可能出现繁简混用、错字和重复字。朗读测试结果见[完整评估](../../reports/asr/cv21-test.md)，自由对话与长录音表现仍需验证。标准中文改写需另接文本模型。

上游 Hugging Face 模型卡标注 [Apache 2.0](LICENSE-Apache-2.0.txt)。同时保留 [OpenAI Whisper 的 MIT 许可](LICENSE-Whisper.txt)。本目录的模型已按上述流程修改。仓库不分发 Common Voice 原始语料。
