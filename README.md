# YueSense

面向单人粤语录音的离线转写与标准中文转换框架。提供 v1 数据接口、CLI、推理适配器、Whisper LoRA 训练和 CER 评估。权重和真实音频只保存在本地。

[开发框架](.agents/skills/yuesense/SKILL.md) · [语音训练方案](粤语识别训练方案.md) · [situ 任务单](situ任务.md)

## 语音侧训练

从仓库根目录运行。已有本地环境可直接使用 `.\.venv-asr\Scripts\python.exe`。其他机器建议使用独立 Python 3.11 环境，先安装与 GPU 兼容的 PyTorch，再执行以下初始化命令。

```powershell
python -m pip install -r requirements-asr.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-base',revision='e37978b90ca9030d5170a5c07aadb050351a65bb',allow_patterns=['*.json','merges.txt','model.safetensors'],local_dir='models/whisper-base')"
python -m src.asr.fleurs
```

以上步骤需要网络。样本来自 [Google FLEURS](https://huggingface.co/datasets/google/fleurs) 的 yue_hant_hk 训练集，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。脚本提取 32 条 2–15 秒朗读片段，转为 PCM16 并保留原文。因缺少逐条说话人编号，全部归入同一个未知说话人组，仅作流程短测。清单已存在时跳过下载命令。

本地短测使用以下命令。每次选择新输出目录。

```powershell
$asr = ".\.venv-asr\Scripts\python.exe"
& $asr -m src.asr.train data/fleurs-smoke/manifest.jsonl --smoke --check-only
& $asr -m src.asr.train data/fleurs-smoke/manifest.jsonl --smoke --epochs 2 --out runs/try-01
```

量化前可直接运行 `& $asr -m src.asr.infer sample.wav --adapter runs/try-01/adapter`。省略 --adapter 可对比底座，追加 --check-merge 可检查内存中合并前后的文本一致性。输入须为 16 kHz 单声道 PCM16 WAV，单段不超过 30 秒。

正式训练先准备带有独立 train、dev 的 v1 清单，路径相对清单所在目录。预检在两个集合间检查相同 PCM 内容。训练不读取 test 音频。

```powershell
& $asr -m src.asr.train data/v1/manifest.jsonl --check-only
& $asr -m src.asr.train data/v1/manifest.jsonl --epochs 3 --accumulate 16 --out runs/asr-v1
& $asr -m src score data/v1/manifest.jsonl runs/asr-v1/asr.jsonl
```

默认使用本地多语 Whisper Base、zh/transcribe、LoRA rank 8、AdamW 固定学习率 1e-4、单样本批次和 CUDA 混合精度。普通模式先算原始底座 dev CER，每轮评估一次，保存微调轮次中 CER 最低的 adapter 和同轮 asr.jsonl 供 situ 联调。用 baseline.json 对照是否有提升。短测只取前 32 条训练样本，不评 dev，保存最后一轮。config.json 记录环境与参数，metrics.json 记录损失、梯度及张量峰值显存。adapter 必须加载到对应的原始底座，不能直接传给 whisper-cli。

## 本地快速验证

在仓库根目录用 Python 3.11 及以上运行。以下 PowerShell 示例使用本机 D 盘解释器，其他开发者可将第一行换成 `$python = "python"`。这些命令只用标准库。

```powershell
$python = "D:\Anaconda_itself\python.exe"
& $python -m unittest discover -s tests -v
& $python -m src check examples/v1/manifest.jsonl examples/v1/targets.jsonl
& $python -m src pairs examples/v1/manifest.jsonl examples/v1/targets.jsonl --out runs/demo/train.jsonl
& $python -m src score examples/v1/manifest.jsonl examples/v1/asr.jsonl
```

样例只有人工文本和模拟预测，音频路径仅展示格式。应导出 1 条已审训练句对。模拟 dev 集故意错 1 字，5 个参考字符对应 CER 0.2。这个数字仅验证计算。导出使用独占创建，重跑请换新输出路径。

## 交接与评估

1. 主开发者按 [v1 字段](.agents/skills/yuesense/SKILL.md) 建立 `data/v1/manifest.jsonl`，音频路径相对清单所在目录。session 使用全局唯一的原录音编号，切片共享该编号。check 校验元数据，不打开音频或检测声纹。
2. situ 维护同目录 `targets.jsonl`，只需共享去标识化的必要字段。pairs 按 id 匹配、排除非 train、未审核和空白句对，导出 id、text、chinese。真实数据和运行输出默认由 Git 忽略。
3. 主开发者运行 predict 导出单个 split 的预测。score 默认评 dev，要求预测 ID 与所选集合完全相同。同一批预测使用一个版本。基础 CER 使用 NFKC、小写、去标点和空白，保留繁简差别。纯静音集合的 CER 为 null。测试集留到双方冻结模型后再用。

## 接入本地模型

语音侧由 `src/asr/` 调用支持 JSON 输出的 whisper.cpp CLI。准备多语版 GGML 模型、16 kHz 单声道 PCM16 WAV。将 whisper-cli 放入 PATH，或用 `--executable` 指定程序路径。整段 WAV 交给该引擎切分，框架按时间排序和去除完全重复的相邻片段。暂未实现独立 VAD、部分重叠合并或噪声识别。

```powershell
& $python -m src transcribe sample.wav --model models/ggml-base.bin --mode cantonese
& $python -m src predict data/v1/manifest.jsonl --model models/ggml-base.bin --version base-v1 --out runs/base-v1/asr.jsonl
& $python -m src score data/v1/manifest.jsonl runs/base-v1/asr.jsonl
```

文本侧由 situ 维护 `src/rewrite/`。当前适配本地 Hugging Face Seq2Seq 目录，要求已导出模型、配置和分词器，输入为无额外提示词的粤语原文。在独立环境中运行 `python -m pip install -e ".[rewrite]"` 安装可选依赖。模型目录默认是工作路径下的 models/rewrite。推理只读取本地文件。安装后可用 `yuesense` 代替 `python -m src`。

```powershell
yuesense rewrite "我聽日唔使返工" --rewrite-dir models/rewrite
yuesense transcribe sample.wav --model models/ggml-base.bin --mode both --rewrite-dir models/rewrite
```

`cantonese` 只运行识别，`chinese` 只返回标准中文，`both` 输出两者。若文本模型尚未交付，可单独运行语音侧。接口测试使用替身，实际模型效果仍待带权重联调。
