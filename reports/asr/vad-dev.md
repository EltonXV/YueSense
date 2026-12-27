# YueSense 语音检测与长音频复测

2026-12-27，在 Windows 上以 whisper.cpp v1.8.2、Q8_0 和 6 个 CPU 线程进行。只使用 Common Voice 21.0 粤语 dev，未重新训练、修改权重或使用 test 选参。

## 短句回归

固定使用原 CPU 基准的 160 条 dev 录音，保留原有顺序。重新逐条解码，未复用历史预测。开启均衡检测后 159 条完整保留，1 条裁剪，160 条输出与原基准逐字一致。共 1,633 个规范化参考字符，317 个编辑错误，CER 19.41%，整句正确 37 条。这个结果只证明在该组样本上未观察到回退，未证明噪声环境下准确率提高。

| 错误 | 次数 |
|---|---:|
| 替换 | 302 |
| 删除 | 9 |
| 插入 | 6 |

替换中，OpenCC 单字转简一致的有 3 次，粤拼候选含相同读音和声调的有 138 次，其余 161 次。分类先判断繁简，再判断同音。多音字和异体字需要结合原音人工核实。

## 长音频与边界

按原顺序拼接前 24 条录音，每条后加 1 秒静音，总计 125.016 秒。开启均衡检测后输出 24 个片段，逐段确认与相应原录音时间区间有交集。按对应原句分别计分为 52 / 241，CER 21.58%。关闭检测后按最长 28 秒强制分段，输出 5 段，接缝重叠 600 毫秒，最后一段结束于 125,016 毫秒。此测试不代表真实会议、多人抢话或长时间背景噪声下的效果。

时间戳对应送入模型的音频窗口，包含边缘留白。仅在相邻窗口有时间重叠时消除完全相同的 2 至 8 字接缝，仍可能保留近似重复或误删有意重复。暂停在处理检查点生效，续转缓存仅保留在当前桌面会话内。

## 复现和检查

安装 requirements-asr.txt，准备 data/cv21/manifest.jsonl、dev 音频和 runs/cpp-cv21/q8_0.jsonl 基准预测。以下命令要求新的输出目录。

```powershell
$asr = ".\.venv-asr\Scripts\python.exe"
& $asr -m src.asr.verify_vad --out runs/vad-repeat
& $asr -m src transcribe runs/vad-repeat/long.wav --model models/yuesense-cv21/q8_0.bin --executable build/whisper-v1.8.2/whisper-cli.exe --vad off --segments
```

本次最终实测文件在 runs/vad-clean，报告明细在 analysis 子目录。早期开发时，批量识别器按片段时间跨录音复用缓存，污染了部分试验。runs/vad-dev、runs/vad-final、runs/vad-verified 均不用于报告。修复后默认每次调用独立缓存，显式续转按音频路径、文件属性、检测模式和片段边界区分，桌面应用另按模型与线程设置隔离。

## Windows 便携版

实际解压验证了 ZIP 完整性、两份模型 SHA-256、移除 Python 和 Anaconda 搜索路径后的原生 Windows 启动及 Q8/Q5 转写。修复了 Conda DLL 混用和 pkg_resources 引入 backports 的启动故障。ASR 环境通过 29 项测试，另 5 项桌面测试在 Qt 环境全部通过。

本次本地包 `dist/YueSense-Desktop-VAD-win64.zip` 的 SHA-256 为 `e5be2f37dfef32161d75ed483c28c658898772c744e5387fff24e9ebca7e6bdc`。
