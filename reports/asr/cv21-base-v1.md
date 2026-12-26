# YueSense · Common Voice 21.0 粤语 LoRA 实验

本机运行目录为 `runs/cv21-base-v1/`。选用第二轮第 928 步的 `adapter/`。它依赖原始 Whisper Base。第三轮的训练状态保存在 last.pt，供实验追溯。

| 固定验证样本 | 错误字符 / 参考字符 | CER |
|---|---:|---:|
| 原版 Whisper Base | 3033 / 5227 | 58.03% |
| 第 1 轮 | 965 / 5227 | 18.46% |
| 第 2 轮 | 885 / 5227 | 16.93% |
| 第 3 轮 | 889 / 5227 | 17.01% |

**复核**　从 dev 剩余样本中排除选模用的 ID 和相同规范化句子，按种子 73 抽取 512 条，覆盖 168 位说话人。复核与选模间可能有相同说话人。重新载入适配器后，CER 从 2636/5358（49.20%）降至 1026/5358（19.15%），相对降低 61.08%。没有空输出。对 cv21-33018332 的单条 FP32 解码，内存中合并前后文本相同。测试集没有参与评估。这些结果只反映当前版本的朗读任务。

## 数据和配置

- [粤语镜像及版本](https://huggingface.co/datasets/ming030890/common_voice_21_0_yue/tree/e09415a10a5aced0be938c15e9d2249b6b3cd696)，七个源文件共 485,287,234 字节。校验 LFS SHA-256 或 Git blob ID。数据目录约 2.16 GB。仅训练与验证录音转单声道 16 kHz PCM16。
- 原划分 7417 / 5129 / 5129 条，三组说话人 ID 无交叉。排除 5 条与 dev 或 test 标注规范化后相同的训练文本。最终 7412 条训练录音，95 位说话人，8.28 小时。固定选模集从 dev 按种子 42 抽 512 条，覆盖 164 位说话人。CER 经 NFKC、小写化、去标点和空白，保留繁简差异。
- [配置](../../configs/asr/cv21.yaml) 使用 RTX 4060 Laptop 8 GB、PyTorch 2.11.0+cu128、Transformers 4.50.3、PEFT 0.15.2。Whisper Base 多语版，zh 转写，贪心解码，最多 224 个新 token。LoRA 作用于 q_proj 和 v_proj，rank 8、alpha 16、dropout 0.05，可训练参数 294912。批量 16，AdamW，峰值学习率 0.0002，线性预热衰减，3 轮共 1392 步。训练进度条用时约 12 分 23 秒，不含数据准备与底座评估。
- 本地权重 `runs/cv21-base-v1/adapter/adapter_model.safetensors` 为 1,189,560 字节，SHA-256 为 `e0ffed50a032d75d019509e7594226dae255d9f97b6df81622d5579418ccf844`。文件不随 Git 提交。
- [复现步骤](../../README.md)。在仓库根目录用下列命令转写单声道 16 kHz PCM16 WAV，单段不超过 30 秒。

```powershell
.\.venv-asr\Scripts\python.exe -m src.asr.infer sample.wav --adapter runs/cv21-base-v1/adapter
```
