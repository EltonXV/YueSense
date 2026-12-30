"""Audit offline Q8 comparisons and write the private local report."""
from pathlib import Path
from .v51_select import read, ROOT
from .v51_regression import samples, VERSIONS, digest
from .metrics import evaluate
from .real_scenes import aggregate, better, reference
from .experiment import save_json, atomic_text
from ..subtitles import validate


def verify_previous(previous, current):
    """Fail closed on missing baselines, changed counters or changed subtitle exports."""
    old=read(previous/"details.json")
    new=read(current/"details.json")
    expected={f"{batch}-0-{v}" for batch in ("original","extra","blind") for v in ("v1","v3","v4")}
    for k in sorted(expected):
        if k not in old or old[k]!=new.get(k):
            raise ValueError("Changed regression counters: "+k)
        for suffix in (".srt","-speakers.txt"):
            if (previous/(k+suffix)).read_bytes()!=(current/(k+suffix)).read_bytes():
                raise ValueError("Changed subtitle or turn output: "+k)
    return len(expected)


def paired():
    previous = Path("runs/real-scenes/v134long")
    reproduced = verify_previous(previous,Path("runs/real-scenes/v51reg")) if previous.is_dir() else 0
    selection=read(ROOT/"selection.json")
    arms=selection["dev"]
    long={}
    natural={}
    sentences={}
    names={"v1":"V1","v3":"V3","v4":"V4","v5":"V5","v51":"V5.1"}
    baseline=read(ROOT/"v1/config.json")
    fixtures=samples()
    for v in VERSIONS:
        directory=ROOT/v
        spec=read(directory/"config.json")
        model=Path("models")/("yuesense-subtitle-"+v)
        if (spec["model"]!=digest(model/"q8_0.bin") or
                any(spec[k]!=baseline[k] for k in ("exe","manifest","threads","mode","seed"))):
            raise ValueError("Inconsistent runtime")
        if v in ("v5","v51"):
            info=read(model/"export.json")
            run="mix-v5-local" if v=="v5" else "v51-"+selection["winner"]
            if (info["merge_matches"]!=20 or info["artifacts"]["q8_0.bin"]["sha256"]!=spec["model"]
                or info["adapter_sha256"]!=digest(Path("runs")/run/"adapter/adapter_model.safetensors")):
                raise ValueError("Merge or export mismatch")
        full=Path("runs/real-scenes")/("v51best" if v=="v51" else "v51reg")
        details=read(full/"details.json")
        long[v]={}
        for batch in ("original","extra","blind"):
            key=batch+"-0-"+v
            record=details[key]
            cues=reference((full/(key+".srt")).read_text(encoding="utf8"),record["duration"])
            validate(cues,record["duration"])
            if len(cues)!=record["cues"]:
                raise ValueError("Subtitle count mismatch")
            long[v][batch]=record
        if aggregate(long[v].values())!=read(full/"summary.json")["all-"+v]:
            raise ValueError("Aggregation mismatch")
        natural[v]=read(directory/"uncut.json")
        for key,record in natural[v].items():
            if record["cues"]:
                cues=reference((directory/(key+".srt")).read_text(encoding="utf8"),record["duration"])
                validate(cues,record["duration"])
        for group in (natural,long):
            if len(group[v])!=(5 if group is natural else 3) or {
                k:(r["chars"],r["duration"]) for k,r in group[v].items()}!={
                k:(r["chars"],r["duration"]) for k,r in group["v1"].items()}:
                raise ValueError("Reference mismatch")
        sentences[v]=read(directory/"utterances.json")
        for group,rows in fixtures.items():
            refs={r["id"]:r for r in rows}
            metrics=evaluate(refs,read(directory/(group+".json")))
            if metrics!=sentences[v][group]:
                raise ValueError("Sentence score mismatch")
    def summary(data):
        return {v:aggregate(rows.values()) for v,rows in data.items()}
    def stable(v):
        return all(better(aggregate([group["v1"][key]]),aggregate([group[v][key]]))
                   for group in (long,natural) for key in group["v1"])
    stability={v:stable(v) for v in VERSIONS if v!="v1"}
    save_json(ROOT/"comparison.json",dict(dev=selection,tracks=summary(long),uncut=summary(natural),
                                         samples=sentences,stable=stability))
    lines=["# YueSense 本地回归与 V5.1 选模","",
           "桌面日常推荐为 V1。保留 V3 多人对话和 V4 广州口语选项。V5、V5.1 只用于本地实验。", "",
           "## V5.1 训练","",
           "三组从 V4 开始，使用相同的 3,991 条训练样本预算和 785 条开发样本，单轮 250 步，种子 505，批量 8，梯度累积 2，学习率 5e-6。V5 历史结果仅供参考，其训练轮数及学习率不同。", "",
           "对照组沿用 V5 清单。清洗组在 399 条广州原句中按上下文规范化粤语用字，同步更新合成对话标签，保留原始标注。降比例组在清洗基础上用对应广州单句替换 928 条跨库合成对话，合成占比由 51.32% 降至 28.06%。三组不改变开发文本。比例调整也改变训练时长与跨库语音占比。", "",
           "按开发集微平均字错率选模，平局依次比较带噪对话和广州单句。选中 "+selection["winner"]+"。不使用留出集或桌面指标选模。", "",
           "| 版本 | 综合 CER | 广州 | 合成对话 | CV21 | FLEURS |","|---|---:|---:|---:|---:|---:|"]
    for arm,groups in arms.items():
        lines.append("| "+arm+" | "+" | ".join(f"{groups[k]['cer']:.2%}" for k in ("all","gz","turn","cv","fleurs"))+" |")
    lines+=["","## 固定逐句样本","",
            "whisper.cpp Q8，CPU 6 线程，zh，贪心解码。固定种子抽取开发集 FLEURS ≥10 秒长句 24 条、12 dB 合成双人对话 24 条、≤3 秒广州与 CV21 短句各 12 条。按 ID 复算字符编辑距离，保留繁简差异。仅反映本批开发样本。","",
            "| 版本 | 长句 CER | 带噪 CER | 短句 CER |","|---|---:|---:|---:|"]
    for v,g in sentences.items():
        lines.append("| "+names[v]+" | "+" | ".join(f"{g[k]['cer']:.2%}" for k in ("long","noise","short"))+" |")
    lines+=["","## 桌面流程","",
            "均衡模式，Q8，CPU 6 线程，神经网络 VAD、说话人区分、强制对齐和自适应字幕。CER 使用统一字形后的拼接字幕。IoU 按字幕区间交并比统计，起止边界分别以 300 毫秒容差一对一匹配。按原始计数汇总。","",
            "三条长轨是 22 段真实多人录音的固定拼接，共 472.561 秒。另测五段未经拼接的 WSYue 原录音，单段约 30 秒。两套可能共享素材，分别汇总。没有带参考字幕的连续数分钟原录音，不能据此推断长场景稳定性。","",
            "每条录音均要求 CER 更低、IoU 和边界 F1 更高，且漏显、多显和短字幕比例不升。通过该检查的候选为 "+("、".join(names[v] for v,ok in stability.items() if ok) or "无")+"。该检查不自动变更桌面默认模型。"]
    for label,group in (("拼接多人长轨",long),("连续原录音",natural)):
        lines+=["","### "+label,"","| 样本 | 版本 | CER ↓ | 时间 IoU ↑ | 边界 F1 ↑ | 漏显秒数 | 多显秒数 | <800 ms |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
        for key in ("汇总",*group["v1"]):
            for v,rows in group.items():
                a=aggregate(rows.values() if key=="汇总" else [rows[key]])
                lines.append(f"| {key} | {names[v]} | {a['cer']:.2%} | {a['iou']:.2%} | {a['boundary_f1']:.2%} | {a['missed_ms']/1000:.3f} | {a['extra_ms']/1000:.3f} | {a['short_rate']:.2%} |")
    if reproduced:
        lines+=["",f"与上轮同配置的 {reproduced} 份 V1、V3、V4 长轨统计、SRT 及说话人时间表逐一一致。"]
    notes = ROOT/"notes.md"
    if notes.is_file():
        lines.append(notes.read_text(encoding="utf8"))
    atomic_text(ROOT/"comparison.md","\n".join(lines)+"\n")
    print("\n".join(lines[:41]))
    print(summary(natural),stability)


if __name__=="__main__":
    paired()
