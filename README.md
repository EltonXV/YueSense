# YueSense

面向单人粤语录音的离线转写与标准中文转换框架。提供桌面界面、CLI、推理适配器、Whisper LoRA 训练和 CER 评估。仓库通过 Git LFS 提供三个版本的粤语转写权重。真实录音和训练断点保留在本地。

## 下载模型

安装 Git LFS 后运行以下命令。已有仓库可在项目根目录运行 `git lfs pull`。

```powershell
git lfs install
git clone https://github.com/EltonXV/YueSense.git
cd YueSense
git lfs fsck
```

推荐使用 [Q8_0](models/yuesense-cv21/q8_0.bin)。[模型卡](models/yuesense-cv21/README.md) 提供文件大小、校验方式和离线推理示例。完整结果见[测试报告](reports/asr/cv21-test.md)。

[开发框架](.agents/skills/yuesense/SKILL.md) · [语音训练方案](粤语识别训练方案.md) · [成员b任务单](成员b任务.md)

## 桌面应用

Windows x64 用户可在本地构建后运行 `dist/YueSense/YueSense.exe`。请保留同目录的 `_internal` 文件夹。仓库不包含桌面安装包、私人录音、实验权重或本地回归报告。

桌面端优先使用本地 V1 Q8，保留手动选择的可用模型。V3 用于多人对话，V4 用于广州口语。V5 系列仅供离线实验。仅有仓库公开模型时，可使用原版 Q8 或 Q5。按 Ctrl+, 打开设置，按 Ctrl+F 查找转写内容。

### 自动生成字幕

均衡模式搭配 Q8 和本地神经网络组件可进行说话人区分和时间对齐。S1、S2 等只代表当前录音中的估计说话人。双击可修改，勾选「导出说话人」后才会写入字幕。程序会在静音和相邻字幕允许的范围内延长短字幕，手动校时不会在导出时重算。

1. 在主页点击「生成字幕」，选择音频或带音轨的视频。支持 MP4、MOV、MKV、WebM 等容器，具体取决于文件编码。多音轨视频默认识别第一条音轨。
2. 识别完成后自动进入工作台。已有转写时点击「字幕工作台」即可复用识别结果。生成时会参考你在主页校对过的文字。
3. 播放时字幕随进度高亮。单击一行跳转试听，双击修改文字或起止时间。可添加、拆分、合并和删除字幕，也可撤销和重做。
4. 导出 UTF-8 编码的 SRT、WebVTT 或 ASS 文件。使用外部播放器时，可将 SRT 和视频放在同一文件夹并使用相同的主文件名。TXT 仅保留文字。

字幕时间根据语音活动和识别片段估算，长句会按标点、字数和时长细分。快速对话或大幅修改过的文字建议试听校准。字幕编辑与主页文字独立，草稿仅在当前媒体的本次会话中保留，请在切换文件或退出前导出。导出不会修改视频。

### 字幕时间轴和画面预览

工作台底部的字幕块可以拖动。拖动两端调整起止时间，拖动中部整体移动，不能越过相邻字幕。滚轮平移时间轴，Ctrl 加滚轮或右侧减号、加号缩放。视频画面直接预览当前句，勾选「导出说话人」后同步显示说话人。点击「字幕样式」调整字体、字号、颜色、粗细、描边、阴影、背景透明度、位置和上下边距，应用后用于 ASS 与 MP4。可选横屏、访谈、竖屏预设，勾选保存为「我的样式」可跨工程复用。Qt 预览与成片的字形和换行可能有细微差异。SRT、VTT 和 TXT 不嵌入样式。

### 本地工程和备份

点击工作台「保存工程」或 Ctrl+S，保存为 .yuesense。工程记录本地媒体路径、转写文本、字幕、样式、播放位置、片段分数与最近最多 5 步字幕撤销记录（历史合计最多 2 万条字幕）。工程不内嵌视频，请保留原媒体。首次保存录音工程时需同意在工程旁保存 WAV。主页「工程」可打开工程或选择自动备份，也可拖入工程文件。移动过的源文件可以重新选择。

修改字幕、样式或说话人显示选项后约 1.2 秒自动备份，退出工作台前补存尚未写入的修改。备份位于本机应用数据目录的「字幕备份」文件夹，包含文字和本地路径，不会自动上传。麦克风录音须先主动保存一次工程以保留音频。自动备份独立于手动保存的工程。

### 单句重识别与低分提示

选中一条不超过 30 秒的字幕，点击「单句重识别」。后台按相同起止时间提取原音，逐一运行已安装的 V1、V3、V4 模型。仅有原版模型时使用可用的 Q8 或 Q5。选择「采用」只改当前句文字，可撤销。V1 保持默认。

桌面离线识别使用 whisper.cpp 完整 JSON 中的文本词元概率。片段均值低于 75% 或最低词元低于 45% 时提示复核，阈值为经验值，未按正确率校准。字幕与多个识别片段重叠时取各项最低值。同一片段切出的多句可能共享提示。点击「下一处复核」跳转。无分数时不推测正确率。

### 视频逐句校对

导入视频并生成字幕后，左侧预览画面，右侧按时间列出每一句。拖动中间分隔条可调整宽度。播放时列表跟随当前字幕，单击任意一行会暂停并跳到该句开头。

点击行末「修改」、双击该行或按 F2 打开单句编辑框。只改文字时，原有时间和说话人保持不变。如需校时，可在同一窗口调整起止时间。点击「保存本句」或按 Ctrl+Enter 确认。取消不会写入修改。可在工作台撤销或重做，导出字幕和 MP4 均使用确认后的内容。纯音频仍使用表格编辑。

### 导出带字幕的 MP4

选择「生成字幕」并导入带音轨的视频。识别完成后，在字幕工作台校对文字和时间，按需勾选「导出说话人」，再点击「导出 MP4」。也可以在已有字幕的工作台直接导出，无需再次识别。只有视频输入才显示此按钮，至少需要一条字幕。

- 字幕以白字深色描边烧录到画面底部，播放器无需外挂字幕。成片中的文字无法单独关闭。需要继续编辑时，请另存 SRT、VTT 或 ASS。
- 采用 FFmpeg 的 libass 和 H.264 编码器，保留第一条音轨并转为 AAC。按显示方向处理画面，奇数宽高补齐到偶数像素。导出需要重新编码，耗时取决于视频长度和分辨率。
- 默认另存为「原名_字幕.mp4」，不能覆盖原视频。可在进度窗口取消。请为临时视频留足磁盘空间。
- 桌面版随附 imageio-ffmpeg，源码运行需安装 requirements-desktop.txt。打包检查可执行 YueSense.exe --check-subtitles 视频路径，需使用包含可识别语音的视频。

### 纠错建议

转写结束后，点击「转写结果」旁的「纠错建议」。默认检查全文，也可以先选中一段文字。五万字以内会在停止输入后自动显示建议数量，更长的文本可点击按钮检查。录音或转写过程中暂停检查。

在「字幕工作台」点击「纠错建议」可检查全部字幕，校对时暂停播放。建议逐条显示原句和候选词，例如“我系屋企”可选择“喺”或“係”。点击候选或「保留原文」会前往下一处，最后一处停留在原位。可返回上一处修改选择。「应用」才会写入，取消会放弃整批选择。一次撤销可还原本批修改，字幕时间和说话人不变。主页文本与已经生成的字幕草稿请分别校对和导出。

候选来自本地粤语用字和上下文规则，数量表示规则命中数，不代表实际错误数或模型置信度。程序不会上传文字、自动改写原文或用校对结果训练模型。

### 保存校对样本

在字幕工作台选中一行，听完并核对起止时间和文字后，点击「保存校对样本」。确认有权使用这段录音后，选择本地文件夹。每个 ZIP 只含当前行的 0.5–30 秒单声道 WAV 和 review.json，不包含原视频或其他字幕。相同音频不会覆盖之前的版本。可按原录音和说话人分别建立文件夹，方便后续分组去重。样本不会自动上传或参与训练，完整字幕仍需另行导出。

### 录音与实时字幕

在设置中选择麦克风，点击顶部「录音」。模型可用时，每次录音默认开启实时字幕。上方显示临时结果，已确认的语句会追加到下方编辑器。关闭开关后继续录音，重新开启只转写之后的语音，时间戳仍从录音起点计算。

点击「结束录音」后可播放、编辑或生成字幕。中途关闭过字幕时，可用「完整转写」补齐整段录音。重新识别前请导出需要保留的校对文字。「取消录音」会丢弃本次录音并恢复之前的文字。

实时处理在本机进行。Qt 采集声音，PyAV 将单声道或双声道音频转换为 16 kHz PCM16，WebRTC 按 30 毫秒判断人声。均衡和严格模式按检测到的停顿断句，关闭检测时只将全零帧视为静音，持续底噪可能触发识别。

模型按逐步增长的语音窗口重复解码。连续讲话约每 12 秒确认一段，强制切分保留约半秒重叠。临时字幕最快约每 720 毫秒请求一次，实际更新取决于 CPU 速度。后台优先处理完整语句，丢弃过期预览。模型繁忙时，结束录音后仍可能等待数秒。若出现断句错误，可对保留的录音点击「重新转写」。

延迟显示的是从音频窗口末端到解码返回的时间，包含排队等待。实时模式导出的 JSON 增加 `live` 和 `first_caption_ms`，后者从启动采集算起，包含开始说话前的等待。此处的时间戳为语音窗口范围。退出应用前请导出需要保留的文字。

使用 `python build_desktop.py --distpath dist/live` 生成独立目录。可用 `YueSense.exe --check-live sample.wav` 按实际语速回放一段有声文件，返回 0 表示完成转写且有文本。这项自检不会打开麦克风。

### 文件转写与普通录音

在「设置 → 语音检测」选择均衡、严格或关闭。均衡模式适合日常转写，严格模式更容易过滤噪声，也可能丢失轻声。漏字时可关闭检测重试。长录音显示当前片段、进度和最近一段预览。暂停在检测检查点或当前片段结束后生效。取消会保留原有编辑内容，同一窗口内保持音频、模型、线程与检测模式不变，可点击「继续转写」复用已完成的片段。退出后缓存失效。

点击文本框或「编辑」可直接输入、粘贴、校对，也可以不导入录音直接写文字。支持撤销和重做。实时字幕期间可修改下方已确认的文字，新语句追加在末尾，结束时保留校对结果。取消实时录音会恢复录音前的文本。文件导入和文件识别期间暂时只读。

JSON 导出的 `cantonese` 是当前编辑结果，`original_segments` 是识别时的原始片段，时间以原录音起点为零，单位为毫秒。时间范围包含上下文，可能重叠。手动编辑不会重算时间。

1. 拖入一份本机音频，或按 Ctrl+O 选择。也可点击「录音」，说完后点击「结束录音」。若录音不可用，请检查 Windows 麦克风权限和设置中的输入设备。
2. 点击播放，或点击、拖动波形定位。按 Ctrl+Enter 开始粤语转写。短句处理可能只显示活动条，进度来自本机推理引擎。
3. 在结果区直接修改文本，点击「复制」或按 Ctrl+S 导出 TXT、JSON。切换音频或关闭窗口前请导出要保留的文本。录音和转码缓存只供当前会话使用，不会自动保存到历史记录。
4. 设置中可选择 Q8、Q5 和 CPU 线程数。默认 Q8，按需加载。应用仅提供本地粤语原文识别，未集成标准中文转换模型。

开发环境使用 Python 3.11，桌面推理无需训练环境。源码运行需要先准备后文中的 whisper.cpp 工具及两份量化模型。

```powershell
python -m venv .venv-desktop
$gui = ".\.venv-desktop\Scripts\python.exe"
& $gui -m pip install -r requirements-desktop.txt
& $gui -m src.desktop
& $gui -m unittest discover -s tests -p test_desktop.py
& $gui build_desktop.py
```

构建前请将旧的 dist/YueSense 移至其他目录，避免覆盖。构建后可用 `YueSense.exe --check-audio 音频路径` 本地自检，使用包含可辨粤语的录音。返回 0 表示可用模型均成功输出文本。发布给第三方前需核实模型、数据和随附依赖的许可。

界面组件位于 `src/desktop/view.py` 和 `widgets.py`，窗口控制与媒体会话由 `app.py` 管理，`jobs.py` 负责后台任务。音频转换与引擎控制位于 `service.py`，继续复用项目的 WhisperCpp 及 YueSense 管线。

## 语音侧训练

### Common Voice 21.0 粤语

本项目使用 [Common Voice 21.0 粤语镜像](https://huggingface.co/datasets/ming030890/common_voice_21_0_yue/tree/e09415a10a5aced0be938c15e9d2249b6b3cd696) 的 train、dev、test 音频包及四份 TSV 索引。先按下方说明安装训练依赖、准备本地多语 Whisper Base。仅首条下载命令需要联网获取数据，已有缓存时用第二条命令离线核验。首次准备包含 485 MB 原始文件和约 1.67 GB 的转换结果。测试音频保留在压缩包内。

```powershell
$asr = ".\.venv-asr\Scripts\python.exe"
& $asr -m src.asr.common_voice --download
& $asr -m src.asr.common_voice --verify-only
& $asr -m src.asr.train --config configs/asr/cv21.yaml --check-only
& $asr -m src.asr.train --config configs/asr/cv21.yaml --out runs/cv21-new
& $asr -m src.asr.verify_cv21 runs/cv21-new
& $asr -m src.asr.infer sample.wav --adapter runs/cv21-new/adapter
```

已有七个原始文件和 source.json 时可省略 --download 在本地重新生成清单。保留原始划分，检查说话人、音频及归一化后重复的朗读文本。data/cv21/manifest.jsonl 保存清洗后的训练和验证数据。fit.jsonl 取全部合格训练样本和固定 512 条 dev 录音。另取 512 条无重复文本的 dev 录音进行一次训练后复核，结果保存在 heldout.json。这些指标代表朗读数据，不能直接外推到多人对话。

[本次配置](configs/asr/cv21.yaml) 使用 16 条一批、峰值学习率 0.0002、3 轮。显存不足可在新实验中使用 --batch-size 4 --accumulate 4 --eval-batch-size 4 --checkpointing。推理使用训练时对应的底座和 adapter 目录。不要分发原始录音或含贡献者信息的索引，发布模型前需核对来源条款。

### 环境和 FLEURS 小样本验证

从仓库根目录运行。已有本地环境可直接使用 `.\.venv-asr\Scripts\python.exe`。其他机器建议使用独立 Python 3.11 环境，先安装与 GPU 兼容的 PyTorch，再执行以下初始化命令。

```powershell
python -m pip install -r requirements-asr.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-base',revision='e37978b90ca9030d5170a5c07aadb050351a65bb',allow_patterns=['*.json','merges.txt','model.safetensors'],local_dir='models/whisper-base')"
python -m src.asr.fleurs
```

以上步骤需要网络。样本来自 [Google FLEURS](https://huggingface.co/datasets/google/fleurs) 的 yue_hant_hk 训练集，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。脚本提取 32 条 2–15 秒朗读片段，转为 PCM16 并保留原文。因缺少逐条说话人编号，全部归入同一个未知说话人组，仅作流程短测。清单已存在时跳过下载命令。

本地短测使用以下命令。新实验选择空闲的输出路径。原有命令行参数仍可用。

```powershell
$asr = ".\.venv-asr\Scripts\python.exe"
& $asr -m src.asr.train data/fleurs-smoke/manifest.jsonl --smoke --check-only
& $asr -m src.asr.train data/fleurs-smoke/manifest.jsonl --smoke --epochs 2 --out runs/try-01
```

### 断点续训和训练曲线

可用 [短测配置](configs/asr/smoke.yaml) 做一次暂停和恢复实验。下列第一条命令在第 1 次优化器更新后暂停，第二条继续剩余 3 次更新。若要连续跑完，省略 --pause-after 和第二条命令。先在项目训练环境中安装 requirements-asr.txt 新增的依赖。

```powershell
$asr = ".\.venv-asr\Scripts\python.exe"
& $asr -m src.asr.train --config configs/asr/smoke.yaml --out runs/demo-01 --pause-after 1
& $asr -m src.asr.train --config configs/asr/smoke.yaml --out runs/demo-01 --resume
& $asr -m tensorboard.main --logdir runs/demo-01/events --host 127.0.0.1 --port 6006
```

浏览器打开 http://127.0.0.1:6006 查看损失、梯度范数、学习率、显存和可用的 dev CER。命令行显示步数、速度和预计剩余时间。也可以使用 --no-tensorboard 关闭事件写入，直接阅读运行目录中的 report.md。

- 命令行参数优先于 YAML。相对路径以运行目录为基准。未指定配置时继续使用固定学习率。两份 YAML 都使用线性预热和衰减。
- 短测默认开启 deterministic，使用确定性算法和 eager 注意力，便于在同一设备和软件环境上对照连续训练与断点恢复。该模式可能增加显存和耗时。正式配置默认关闭，可在新实验开始时加 --deterministic。
- 每 save_every 次更新及每轮结束时替换 last.pt，包含 LoRA 权重、优化器、混合精度和随机状态。意外退出后使用相同配置和 --out 加 --resume。最近一次保存后的工作会重跑。只加载自己生成的断点。旧版仅含 adapter 的目录无法完整续训。
- 恢复时核对清单、音频内容、底座、设备、依赖版本和训练参数。不要修改总轮数或对同一目录并行写入。completed 和 early_stopped 表示已结束。adapter 用于推理，在每轮结束后按评估结果保存，与 last.pt 用途不同。
- [正式配置](configs/asr/train.yaml) 需要自行准备独立 dev。连续 3 轮 dev CER 未严格改善则早停。短测不启用早停，也不生成验证集成绩。

量化前可直接运行 `& $asr -m src.asr.infer sample.wav --adapter runs/try-01/adapter`。省略 --adapter 可对比底座，追加 --check-merge 可检查内存中合并前后的文本一致性。输入须为 16 kHz 单声道 PCM16 WAV，单段不超过 30 秒。

正式训练先准备带有独立 train、dev 的 v1 清单，路径相对清单所在目录。预检在两个集合间检查相同 PCM 内容。训练不读取 test 音频。

```powershell
& $asr -m src.asr.train data/v1/manifest.jsonl --check-only
& $asr -m src.asr.train data/v1/manifest.jsonl --epochs 3 --accumulate 16 --out runs/asr-v1
& $asr -m src score data/v1/manifest.jsonl runs/asr-v1/asr.jsonl
```

默认使用本地多语 Whisper Base、zh/transcribe、LoRA rank 8、AdamW 固定学习率 1e-4、单样本批次和 CUDA 混合精度。普通模式先算原始底座 dev CER，每轮评估一次，保存微调轮次中 CER 最低的 adapter 和同轮 asr.jsonl 供 成员b 联调。用 baseline.json 对照是否有提升。短测只取前 32 条训练样本，不评 dev，保存最后一轮。config.json 记录环境与参数，metrics.json 记录损失、梯度及张量峰值显存。adapter 必须加载到对应的原始底座，不能直接传给 whisper-cli。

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
2. 成员b 维护同目录 `targets.jsonl`，只需共享去标识化的必要字段。pairs 按 id 匹配、排除非 train、未审核和空白句对，导出 id、text、chinese。真实数据和运行输出默认由 Git 忽略。
3. 主开发者运行 predict 导出单个 split 的预测。score 默认评 dev，要求预测 ID 与所选集合完全相同。同一批预测使用一个版本。基础 CER 使用 NFKC、小写、去标点和空白，保留繁简差别。纯静音集合的 CER 为 null。测试集留到双方冻结模型后再用。

## 接入本地模型

语音侧由 `src/asr/` 调用支持 JSON 输出的 whisper.cpp CLI。准备多语版 GGML 模型、16 kHz 单声道 PCM16 WAV。将 whisper-cli 放入 PATH，或用 `--executable` 指定程序路径。默认使用 6 个 CPU 线程、中文转写和贪心解码。

### 语音检测与长音频

查看[均衡模式验证结果、长录音实测与复现命令](reports/asr/vad-dev.md)。

更新对应环境依赖后，`transcribe` 默认启用 WebRTC VAD，`predict` 为兼容旧评测需显式指定 `--vad` 才走分段流程。支持 `balanced`、`strict` 和 `off`，关闭检测时仍按时长切分。示例在项目根目录执行。

```powershell
$asr = ".\.venv-asr\Scripts\python.exe"
& $asr -m src transcribe sample.wav --model models/yuesense-cv21/q8_0.bin --executable build/whisper-v1.8.2/whisper-cli.exe --vad balanced --segments
```

检测按 30 毫秒读取音频，在连续 660 毫秒无活动后分段，前后各保留最多 240 毫秒上下文，并合并邻近的零碎片段。均衡模式下，检测到人声、时长不超过 12 秒且无 2 秒以上空隙的短句保留原音频。连续语音每段最长 28 秒，强制切分时重叠 600 毫秒，仅对有重叠的接缝消除 2 至 8 个完全相同的首尾字符。时间为分段边界，未做逐字对齐。每段独立启动一次引擎，长录音有额外加载开销。

### 错误分析

使用 ASR 环境安装新版 `requirements-asr.txt`。以下命令分析固定的 160 条 Q8 验证预测，输出目录必须是新目录。

```powershell
& $asr -m src analyze data/cv21/manifest.jsonl runs/cpp-cv21/q8_0.jsonl --split dev --partial --out runs/q8-diagnostics
```

默认要求所选集合与预测 ID 完全一致。`--partial` 允许子集，仍拒绝跨集合、未知 ID 和混合版本。`--basic` 跳过语言学分类，无需安装 OpenCC 与 ToJyutping。

- `summary.json` 汇总 CER、整句命中数与替换、删除、插入统计。
- `confusions.csv` 列出高频错误字对。先判断 OpenCC 单字转简是否一致，再检查粤拼候选读音是否包含同声调的交集。多音字可能误判，标签仅供人工复核。
- `characters.csv` 按参考字统计替换与删除次数、出现频次和错误率。
- `groups.csv` 分时长区间和说话人统计 CER，`clips.csv` 展示各句原文和预测。涉及原始文本和说话人标识的文件请保留在本地。

构建新版可使用 `python build_desktop.py --distpath dist/vad`，添加 `--console` 可诊断依赖加载问题。对 Conda 派生的虚拟环境，构建脚本优先使用当前解释器配套的 DLL，排除旧版 Python 的 pkg_resources 兼容分支。

```powershell
& $python -m src transcribe sample.wav --model models/ggml-base.bin --mode cantonese
& $python -m src predict data/v1/manifest.jsonl --model models/ggml-base.bin --version base-v1 --out runs/base-v1/asr.jsonl
& $python -m src score data/v1/manifest.jsonl runs/base-v1/asr.jsonl
```

文本侧由 成员b 维护 `src/rewrite/`。当前适配本地 Hugging Face Seq2Seq 目录，要求已导出模型、配置和分词器，输入为无额外提示词的粤语原文。在独立环境中运行 `python -m pip install -e ".[rewrite]"` 安装可选依赖。模型目录默认是工作路径下的 models/rewrite。推理只读取本地文件。安装后可用 `yuesense` 代替 `python -m src`。

```powershell
yuesense rewrite "我聽日唔使返工" --rewrite-dir models/rewrite
yuesense transcribe sample.wav --model models/ggml-base.bin --mode both --rewrite-dir models/rewrite
```

`cantonese` 只运行识别，`chinese` 只返回标准中文，`both` 输出两者。若文本模型尚未交付，可单独运行语音侧。双输出仍待文本模型联调。

## Windows 离线转写与模型导出

本机生成的 `dist/YueSense-q8_0-win64.zip` 和 `dist/YueSense-q5_0-win64.zip` 都可独立使用。解压到可写目录，将单个 16 kHz 单声道 PCM16 WAV 拖到 YueSense.cmd 上。结果保存在同目录的 clip-编号.txt。无需 Python、GPU 和网络。包内包含量化后的完整语音模型，不含标准中文改写模型、音频和原始数据。离线包由 Git 忽略。

在当前仓库内直接运行：

```powershell
.\.venv-asr\Scripts\python.exe -m src transcribe sample.wav --model models/yuesense-cv21/q8_0.bin --executable build/whisper-v1.8.2/whisper-cli.exe
```

重新构建需要训练环境、原始底座、runs/cv21-base-v1/adapter 与相应配置、CV21 验证 WAV 和两份清单。将 [whisper.cpp v1.8.2 的 whisper-bin-x64.zip](https://github.com/ggml-org/whisper.cpp/releases/download/v1.8.2/whisper-bin-x64.zip) 中 Release 下的 DLL、whisper-cli.exe、quantize.exe，以及同版本的 [convert-h5-to-ggml.py](https://raw.githubusercontent.com/ggml-org/whisper.cpp/v1.8.2/models/convert-h5-to-ggml.py) 放入 build/whisper-v1.8.2/。将 [whisper.cpp](https://raw.githubusercontent.com/ggml-org/whisper.cpp/v1.8.2/LICENSE)、[GGML](https://raw.githubusercontent.com/ggml-org/ggml/master/LICENSE)、[Whisper](https://raw.githubusercontent.com/openai/whisper/main/LICENSE) 的许可证分别保存为 whisper.cpp-LICENSE.txt、ggml-LICENSE.txt、whisper-LICENSE.txt。首次构建时导出目录、评测目录与 ZIP 文件须为新路径，避免覆盖已有成果。

```powershell
$asr = ".\.venv-asr\Scripts\python.exe"
# 仓库已含发布模型。重新导出请使用新的目录，以下基准与打包命令默认读取发布模型。
& $asr -m src.asr.export --out models/cv21-rebuilt
& $asr -m src.asr.benchmark_cpp --out runs/cpp-cv21 --count 160 --threads 6
& $asr -m src.asr.package_cpu q8_0
& $asr -m src.asr.package_cpu q5_0
```

导出会验证底座摘要，对照 20 条录音的合并前后文本，写出 models/yuesense-cv21/hf/ 完整模型、f16.bin、q8_0.bin、q5_0.bin 和校验清单 export.json。基准中每种精度只启动一次进程。首条计入 CER，预热后的 RTF 仅统计其余录音。拖放启动器每次都需要加载模型。

### 完整测试集评估

[CV21 粤语测试报告](reports/asr/cv21-test.md) 对比原版 Whisper Base、YueSense FP16、Q8_0 和 Q5_0。测试集已用于本轮冻结模型评估。后续训练、参数选择与误差驱动开发请继续使用 train 和 dev。

复现需要 Python 3.11、ASR 依赖、保留原始分包的 data/cv21/raw、fit.jsonl 和训练 WAV，以及上述导出结果与转换工具。将 [whisper.cpp v1.8.2 CUDA 11.8](https://github.com/ggml-org/whisper.cpp/releases/download/v1.8.2/whisper-cublas-11.8.0-bin-x64.zip) 的 whisper-cli.exe 和相应 DLL 放入 build/cv21-gpu11，确保能加载 CUDA 11 的 cuBLAS DLL。本次使用 nvidia-cublas-cu11 11.11.3.6。首次生成原版 GGML 底座及测试清单时运行

```powershell
$asr = ".\.venv-asr\Scripts\python.exe"
& $asr -c "from pathlib import Path; import numpy as np; from transformers import WhisperProcessor; d=Path('build/cv21-eval/whisper/assets'); d.mkdir(parents=True, exist_ok=True); p=WhisperProcessor.from_pretrained('models/whisper-base', local_files_only=True); np.savez(d/'mel_filters.npz', mel_80=p.feature_extractor.mel_filters.T.astype('float32'))"
& $asr build/whisper-v1.8.2/convert-h5-to-ggml.py models/whisper-base build/cv21-eval build/cv21-eval
& $asr -m src.asr.prepare_test
```

执行评估或从已有批次恢复，成功后再生成对照表

```powershell
& $asr -m src.asr.evaluate_test
if ($LASTEXITCODE -eq 0) { & $asr -m src.asr.report_test }
```

默认结果目录为 runs/cv21-test。config.json 记录引擎、权重、清单的 SHA-256 和参数。每批最多 256 条，配置不一致时停止恢复。comparison.csv 含参考文本和转录结果，仅保存在本地。
