"""Local, advisory Cantonese corrections. Offsets refer to the original Python string."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Suggestion:
    start: int
    end: int
    original: str
    choices: tuple[str, ...]
    reason: str


# Only the matched characters change. Lookarounds leave adjacent errors detectable.
_RULES = (
    (r"(?<=[我你佢距])地(?![理球震面區区方圖图鐵铁])", ("哋",), "人称代词的复数后缀"),
    (r"(?<![相間间差離离焦行軸轴])距(?=[地哋講讲話话知有去係系想會会做睇食要唔喺])",
     ("佢",), "第三人称代词"),
    (r"(?<=[我你佢哋地仲就])系(?=度|屋企|邊度|边度)", ("喺", "係"), "位置或判断，按原意选择"),
    (r"(?<=[我你佢哋地都就又仲真唔吾五只淨净即應应该該])(?:系|繫)(?![統统列数數所主任带帶])",
     ("係",), "判断或肯定语气"),
    (r"(?:系|繫)(?=咪|唔係|唔系|呀|咯|嘅)", ("係",), "粤语判断词"),
    (r"(?<=[我你佢哋地仲就])係(?=度|屋企|邊度|边度|公司入面)", ("喺",), "表示所在位置"),
    (r"(?<=[我你佢哋地仲就])响(?=度|屋企|邊度|边度)", ("喺",), "表示所在位置"),
    (r"(?<=[我你佢哋地人])既(?=[人屋車车名朋同工書书野嘢])", ("嘅",), "领属助词"),
    (r"(?:(?<=[食飲饮買买做講讲啲乜咩搵])|(?<=[食買买做講讲][左咗]))野(?![生外餐獸兽菜])", ("嘢",), "粤语口语用字"),
    (r"(?<=[呢嗰邊边依])到(?![達达期])", ("度",), "表示地点"),
    (r"果(?=度|啲|個人|个人|陣時|阵时)", ("嗰",), "远指代词"),
    (r"個(?=啲)", ("嗰",), "远指代词"),
    (r"(?<=[我你佢哋地都又仲])無(?=錢|時間|辦法|人|得|問題|嘢)", ("冇",), "粤语否定用字"),
    (r"(?<=[我你佢哋地都又仲])无(?=钱|时间|办法|人|得|问题|嘢)", ("冇",), "粤语否定用字"),
    (r"(?<=[食做去返買买睇聽听講讲寫写走])左(?![右邊边面手腳脚轉转])", ("咗",), "动作完成助词"),
    (r"(?<=[我你佢哋地快過过返出入])黎(?![明氏生太])", ("嚟",), "趋向动词"),
    (r"吾(?=知|係|系|該|该|使|得|好|想|會|会|識|识)", ("唔",), "否定副词"),
    (r"五(?=使|該|该|係|系)", ("唔",), "可能是同音的否定副词"),
    (r"(?<=[去開开個个嘅的])研究會", ("研討會", "研習會"), "活动名称可能相近，请核对原音"),
    (r"(?<=[去開开個个嘅的])研究会", ("研讨会", "研习会"), "活动名称可能相近，请核对原音"),
    (r"(?<=[我你佢哋地])想穩(?=[人份工嘢])", ("想搵",), "表示寻找"),
)
_SCAN = re.compile("|".join(f"(?P<r{i}>{p})" for i,(p, _, _) in enumerate(_RULES)))


def suggest(text):
    """Yield disjoint suggestions in reading order, preferring specific contexts."""
    for match in _SCAN.finditer(text):
        _, choices, reason = _RULES[int(match.lastgroup[1:])]
        yield Suggestion(*match.span(), match.group(), choices, reason)
