"""Caption settings shared by the Qt preview and ASS burn-in."""
import json
from dataclasses import asdict, dataclass
import re

from PySide6.QtCore import Qt, QRectF, QSettings
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainterPath, QPen
from PySide6.QtWidgets import (QDialog, QFormLayout, QSpinBox,
                               QDialogButtonBox, QFontComboBox, QColorDialog, QPushButton,
                               QHBoxLayout, QSlider)
from .widgets import Button, Choice, CheckOption, draw_choice_arrow


class FontChoice(QFontComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        draw_choice_arrow(self)

from ..subtitles import render


@dataclass(frozen=True)
class Style:
    font: str = "Microsoft YaHei UI"
    size: int = 56
    color: str = "#FFFFFF"
    bold: bool = False
    outline: int = 3
    shadow: int = 1
    background: int = 0
    position: int = 2
    margin: int = 68

    def __post_init__(self):
        if not isinstance(self.font,str) or not re.fullmatch(r"[^,\r\n\x00]{1,100}",self.font):
            raise ValueError("无效字体")
        if not isinstance(self.color,str) or not re.fullmatch("#[0-9a-fA-F]{6}",self.color):
            raise ValueError("无效字幕颜色")
        if type(self.bold) is not bool or any(type(v) is not int or not l<=v<=h for v,l,h in (
                (self.size,18,110),(self.outline,0,10),(self.shadow,0,10),
                (self.background,0,100),(self.margin,0,400),(self.position,2,8))) or self.position not in (2,5,8):
            raise ValueError("无效字幕样式")

    def dimensions(self, width):
        scale = min(1, max(.45, width/896))
        return round(self.size*scale), round(self.outline*scale), max(10,round(width*.043))


def styled_ass(cues,duration,style,width=1920):
    text = render(cues,"ass",duration)
    size, stroke, margin = style.dimensions(width)
    rgb = style.color
    color = "&H00"+rgb[5:7]+rgb[3:5]+rgb[1:3]
    alpha = round(255*(1-style.background/100))
    box = 4 if style.background else 1
    back = f"&H{alpha:02X}000000" if style.background else "&H80000000"
    row = (f"Style: Default,{style.font},{size},{color},&H000000FF,&H00161C24,{back},"
           f"{-int(style.bold)},0,0,0,100,100,0,0,{box},{stroke},{style.shadow},"
           f"{style.position},{margin},{margin},{style.margin},1")
    text = text.replace("PlayResX: 1920", f"PlayResX: {width}",1)
    return re.sub(r"^Style: Default,.*$",lambda _:row,text,count=1,flags=re.M)


def paint_caption(p, rect, text, style):
    if not text or rect.height()<2:
        return
    p.save()
    p.setClipRect(rect)
    p.translate(rect.topLeft())
    scale = rect.height()/1080
    p.scale(scale,scale)
    width = rect.width()/scale
    size,stroke,margin = style.dimensions(width)
    font = QFont(style.font)
    font.setPixelSize(size)
    font.setBold(style.bold)
    fm = QFontMetricsF(font)
    lines = []
    for part in text.splitlines():
        line = ""
        limit = max(1,width-2*margin)
        # Balance wrapped lines to avoid leaving one trailing character on a line.
        natural = fm.horizontalAdvance(part)
        if natural > limit:
            from math import ceil
            limit = min(limit,natural/ceil(natural/limit)+size*.6)
        for ch in part:
            if line and fm.horizontalAdvance(line+ch)>limit and ch not in "。！？、，：；…」』":
                lines.append(line)
                line = ""
            line += ch
        lines.append(line)
    height = fm.height()*len(lines)
    y = {2:1080-style.margin-height,5:(1080-height)/2,8:style.margin}[style.position]
    if style.background:
        w = max(map(fm.horizontalAdvance,lines),default=0)+20
        p.fillRect(QRectF((width-w)/2,y-5,w,height+10),QColor(0,0,0,round(style.background*2.55)))
    path = QPainterPath()
    for line in lines:
        path.addText((width-fm.horizontalAdvance(line))/2,y+fm.ascent(),font,line)
        y += fm.height()
    if style.shadow:
        p.fillPath(path.translated(style.shadow,style.shadow),QColor(0,0,0,150))
    if stroke:
        p.strokePath(path,QPen(QColor("#241C16"),2*stroke,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin))
    p.fillPath(path,QColor(style.color))
    p.restore()


class StyleControl(QHBoxLayout):
    """One keyboard-editable value with coarse drag and precise single steps."""
    def __init__(self, spin, title):
        super().__init__()
        self.setSpacing(5)
        spin.setButtonSymbols(QSpinBox.NoButtons)
        spin.setAlignment(Qt.AlignCenter)
        spin.setFixedSize(60, 32)
        spin.setAccessibleName(title)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimumWidth(90)
        self.slider.setRange(spin.minimum(), spin.maximum())
        self.slider.setValue(spin.value())
        self.slider.setAccessibleName(title + "滑块")
        self.slider.setCursor(Qt.PointingHandCursor)
        self.addWidget(self.slider, 1)
        self.addSpacing(5)
        self.less = Button("", "minus", spin.stepDown, "accent", 32)
        self.more = Button("", "plus", spin.stepUp, "accent", 32)
        for btn, action in ((self.less, "减小"), (self.more, "增大")):
            btn.setFixedWidth(32)
            btn.setAutoDefault(False)
            btn.setAutoRepeat(True)
            btn.setAutoRepeatDelay(370)
            btn.setAutoRepeatInterval(65)
            btn.setAccessibleName(action + title)
            btn.setToolTip(action + title + "，长按连续调整")
        self.addWidget(self.less)
        self.addWidget(spin)
        self.addWidget(self.more)
        self.slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(self.slider.setValue)
        spin.valueChanged.connect(self.update_limits)
        self.update_limits(spin.value())

    def update_limits(self, value):
        self.less.setEnabled(value > self.slider.minimum())
        self.more.setEnabled(value < self.slider.maximum())


class StyleEditor(QDialog):
    def __init__(self, studio):
        super().__init__(studio)
        self.setWindowTitle("字幕样式 · 实时预览")
        self.setMinimumWidth(388)
        self.setStyleSheet("""
            QDialog {background:#FFFFFF;}
            QLabel,QCheckBox {color:#223952; background:transparent; font-size:14px;}
            QComboBox,QSpinBox,QPushButton {background:#F6F8FC;color:#18314B;border:1px solid #DCE4EF;
                border-radius:8px; min-height:30px; padding:0 8px; font-size:14px;}
            QCheckBox {spacing:7px;}
            QCheckBox::indicator {width:20px;height:22px;background:transparent;border:none;}
            QComboBox {padding-right:38px;}
            QComboBox::down-arrow {image:none;}
            QComboBox::drop-down {width:34px;background:transparent;border:0;}
            QComboBox QAbstractItemView {background:white;color:#18314B;selection-background-color:#DCEAFF;
                selection-color:#153E73;}
            QSpinBox {padding:0; font-weight:600; selection-background-color:#175FBF;selection-color:white;}
            QSpinBox:focus,QComboBox:focus,QPushButton:hover {border-color:#4086DC;background:#F4F9FF;}
            QSlider::groove:horizontal {height:4px;background:#DBE4F1;border-radius:2px;}
            QSlider::sub-page:horizontal {background:#3D82DB;border-radius:2px;}
            QSlider::handle:horizontal {width:12px;background:white;border:2px solid #246FCF;
                margin:-6px 0;border-radius:8px;}
            QSlider::handle:horizontal:hover,QSlider::handle:horizontal:pressed {background:#CFE4FF;}
            QDialogButtonBox QPushButton {min-width:66px;}
            QPushButton#applyStyle {background:#1065CE;color:white;border-color:#1065CE;}
            QPushButton#applyStyle:hover {background:#0957BA;}
        """)
        self.original = studio.model.style
        self.studio = studio
        form = QFormLayout(self)
        form.setContentsMargins(20,18,20,18)
        form.setVerticalSpacing(10)
        form.setHorizontalSpacing(16)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.settings = getattr(studio.parent(), "prefs", None) or QSettings("YueSense","Desktop")
        self.templates = [self.original, Style(), Style(size=62,background=62,shadow=0),
                          Style(size=68,bold=True,margin=165,outline=5)]
        self.presets = Choice()
        self.presets.addItems(["当前工程","横屏 · 经典","访谈 · 深色底","竖屏 · 短视频"])
        try:
            custom = Style(**json.loads(self.settings.value("captionPreset","")))
        except (TypeError,ValueError):
            pass
        else:
            self.templates.append(custom)
            self.presets.addItem("我的样式")
        form.addRow("预设",self.presets)
        self.fonts = FontChoice()
        self.fonts.setCurrentFont(QFont(self.original.font))
        form.addRow("字体",self.fonts)
        self.bold = CheckOption("粗体")
        self.bold.setChecked(self.original.bold)
        form.addRow("",self.bold)
        self.spins = {}
        self.controls = {}
        for key,label,lo,hi in (("size","字号",18,110),("outline","描边",0,10),("shadow","阴影",0,10),
                                ("background","背景不透明度",0,100),("margin","上下边距",0,400)):
            spin = QSpinBox()
            spin.setRange(lo,hi)
            spin.setValue(getattr(self.original,key))
            if key == "background":
                spin.setSuffix("%")
            self.controls[key] = StyleControl(spin, label)
            form.addRow(label,self.controls[key])
            self.spins[key]=spin
        self.color = QPushButton(self.original.color)
        self.color.setAutoDefault(False)
        self.color.clicked.connect(self.pick)
        form.addRow("文字颜色",self.color)
        self.place = Choice()
        self.place.addItems(["底部","居中","顶部"])
        self.place.setCurrentIndex((2,5,8).index(self.original.position))
        form.addRow("位置",self.place)
        self.remember = CheckOption("应用时存为「我的样式」")
        form.addRow(self.remember)
        self.presets.activated.connect(self.load_preset)
        actions = QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        actions.button(QDialogButtonBox.Ok).setObjectName("applyStyle")
        actions.button(QDialogButtonBox.Ok).setText("应用")
        actions.button(QDialogButtonBox.Cancel).setText("取消")
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        form.addRow(actions)
        for spin in self.spins.values():
            spin.valueChanged.connect(self.preview)
        self.fonts.currentFontChanged.connect(self.preview)
        self.place.currentIndexChanged.connect(self.preview)
        self.bold.toggled.connect(self.preview)

    def load_preset(self,index):
        style = self.templates[index]
        self.fonts.setCurrentFont(QFont(style.font))
        self.bold.setChecked(style.bold)
        self.color.setText(style.color)
        self.place.setCurrentIndex((2,5,8).index(style.position))
        for name,spin in self.spins.items():
            spin.setValue(getattr(style,name))
        self.preview()

    def accept(self):
        if self.remember.isChecked():
            self.settings.setValue("captionPreset",json.dumps(asdict(self.studio.video.style)))
        super().accept()

    def reject(self):
        self.studio.video.style = self.original
        self.studio.video.update()
        super().reject()

    def pick(self):
        c = QColorDialog.getColor(QColor(self.color.text()),self)
        if c.isValid():
            self.color.setText(c.name())
            self.preview()

    def preview(self):
        self.studio.video.style = Style(font=self.fonts.currentFont().family().replace(","," "),
            bold=self.bold.isChecked(), color=self.color.text(),position=(2,5,8)[self.place.currentIndex()],
            **{k:v.value() for k,v in self.spins.items()})
        self.studio.video.update()
