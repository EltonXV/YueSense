import math
from pathlib import Path
from PySide6.QtCore import Qt, QVariantAnimation, QRectF, QSize, Signal, QPointF, QEasingCurve
from PySide6.QtGui import QBrush, QLinearGradient, QPainterPath, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QPushButton, QWidget, QLabel, QComboBox, QCheckBox


PATHS = {
    "find": "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6",
    "prev": "M5 15l7-7 7 7",
    "next": "M5 9l7 7 7-7",
    "captions": "M5 4h14a3 3 0 0 1 3 3v10a3 3 0 0 1-3 3H5a3 3 0 0 1-3-3V7a3 3 0 0 1 3-3ZM6 12h4m3 0h5M6 16h8m3 0h1",
    "undo": "M9 5l-6 6 6 6M3 11h11a6 6 0 0 1 6 6v2",
    "redo": "M15 5l6 6-6 6m6-6H10a6 6 0 0 0-6 6v2",
    "minus": "M5 12h14",
    "plus": "M5 12h14M12 5v14",
    "settings": "M4 7h4m4 0h8M4 17h9m4 0h3 M12 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
    "mic": "M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0ZM5 10v2a7 7 0 0 0 14 0v-2M12 19v3M9 22h6",
    "folder": "M2 8V5a1 1 0 0 1 1-1h6l3 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2ZM2 10h20",
    "cloud": "M7 18H6a5 5 0 1 1 0-10 6.5 6.5 0 0 1 12.5 1A4.5 4.5 0 0 1 18 18h-1M12 21V11m-4 4 4-4 4 4",
    "copy": "M10 9h9a2 2 0 0 1 2 2v9a1 1 0 0 1-1 1H10a1 1 0 0 1-1-1V10a1 1 0 0 1 1-1ZM5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1",
    "save": "M12 3v12m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4",
    "text": "M6 3h9l5 5v11a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM14 3v6h6M8 13h8M8 17h5",
    "play": "M7 4l13 8-13 8Z", "pause": "M8 5v14M16 5v14",
    "stop": "M6 6h12v12H6Z", "close": "M6 6l12 12M18 6 6 18",
    "wave": "M3 10v4M7.5 6v12M12 2v20M16.5 7v10M21 10v4",
    "shield": "M12 2l8 3v6c0 6-4 9-8 11-4-2-8-5-8-11V5ZM8.5 12l2.5 2.5 4.5-5",
    "pen": "M4 16L16 4q2-2 4 0t0 4L8 20l-5 1ZM14 6l4 4",
    "arrow": "M4 12h16m-6-6 6 6-6 6",
    "chip": "M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3",
}


def glyph(name, color="#1262CC", size=20):
    pix = QPixmap(size*2, size*2)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    width = 2.5 if name in ("wave", "pause") else 1.8
    xml = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{PATHS[name]}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    QSvgRenderer(xml.encode()).render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return pix


def mark():
    """Load the same multi-resolution icon in source, wheel and Windows builds."""
    root = Path(__file__).resolve().parents[1]
    path = root / "brand" / "YueSense.ico"
    if not path.is_file():
        path = root.parent / "assets" / "brand" / "YueSense.ico"
    icon = QIcon(str(path))
    if not icon.availableSizes():
        raise RuntimeError(f"无法加载应用图标 {path}")
    return icon


def label(text="", style="", icon=None, size=18, color="#1262CC"):
    result = QLabel(text)
    result.setTextFormat(Qt.PlainText)
    if icon:
        result.setPixmap(glyph(icon, color, size))
    result.setStyleSheet("background:transparent;" + style)
    return result


class Choice(QComboBox):
    """Draw an explicit indicator independent of the OS palette."""
    def paintEvent(self, event):
        super().paintEvent(event)
        draw_choice_arrow(self)


def draw_choice_arrow(widget):
    p = QPainter(widget)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#0858BD"), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    x, y = widget.width()-20, widget.height()//2
    dy = -2 if widget.view().isVisible() else 2
    p.drawPolyline([QPointF(x-5,y-dy), QPointF(x,y+dy), QPointF(x+5,y-dy)])
    p.end()


class CheckOption(QCheckBox):
    """Preserve checkbox semantics with a visible on/off indicator on dark Windows palettes."""
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(1, (self.height()-18)//2)
        p.setPen(QPen(QColor("#0566D9" if self.hasFocus() or self.isChecked() else "#8996AB"), 1.5))
        p.setBrush(QColor("#0566D9" if self.isChecked() else "#FFFFFF"))
        p.drawRoundedRect(0,0,18,18,5,5)
        if self.isChecked():
            p.setPen(QPen(Qt.white, 2))
            p.drawLine(4,9,8,13)
            p.drawLine(8,13,14,5)


class Button(QPushButton):
    def __init__(self, text, icon, callback, kind="outline", height=38):
        super().__init__(text)
        self.kind = kind
        self.symbol = icon
        self.setFixedHeight(height)
        self.setCursor(Qt.PointingHandCursor)
        self.setIconSize(QSize(18, 18))
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(125)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self.tint)
        self.set_action(text, icon)
        self.clicked.connect(callback)

    def set_action(self, text, icon):
        self.symbol = icon
        self.setText(("  " + text) if text else "")
        self.setIcon(QIcon(glyph(icon, "#ffffff" if self.kind in ("main","danger") else "#30435B", 18)))
        self.tint(0.0)

    def tint(self, amount):
        base, hover, pressed, border = {
            "main": ("#0665D8", "#0059C9", "#0046A8", "#065DCC"),
            "outline": ("#FFFFFF", "#F1F6FF", "#DFEBFF", "#D3DAE5"),
            "flat": ("#FFFFFF", "#F0F4FA", "#DDE9FB", "transparent"),
            "accent": ("#E7F1FF", "#D9E9FF", "#C7DDFF", "#D0E3FC"),
            "danger": ("#C5323F", "#A82432", "#951828", "#B82834")
        }[self.kind]
        a, b = QColor(base), QColor(hover)
        c = QColor(*(round(x+(y-x)*amount) for x,y in zip(a.getRgb()[:3], b.getRgb()[:3])))
        filled = self.kind in ("main","danger")
        fg = "white" if filled else "#054FAE" if self.kind == "accent" else "#24344D"
        highlight = "#721E27" if self.kind == "danger" else "#0858C4"
        focus = "#002D78" if filled else highlight
        pad = 14 if self.text() else 0
        self.setStyleSheet(f"""
        QPushButton {{color:{fg};background:{c.name()};border:1px solid {border};
        border-radius:11px;padding:0 {pad}px;font-size:14px;font-weight:600;}}
        QPushButton:hover {{border-color:{highlight};}}
        QPushButton:focus {{border:2px solid {focus}; padding:0 {max(0,pad-1)}px;}}
        QPushButton:pressed, QPushButton:checked {{background:{pressed};border-color:{focus};padding-top:1px;}}
        QPushButton:disabled {{color:#68748A;background:#F3F5F9;border-color:#EBEEF4;}}
        """)

    def animate(self, end):
        self.anim.stop()
        self.anim.setStartValue(float(self.anim.currentValue() or 0))
        self.anim.setEndValue(end)
        self.anim.start()

    def enterEvent(self, event):
        self.animate(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.animate(0.0)
        super().leaveEvent(event)


class AudioPanel(QFrame):
    """Static sound ribbons indicate the drop target, never the playback level."""
    dragging = False
    empty = True

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        frame = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        edge = QPainterPath()
        edge.addRoundedRect(frame, 22, 22)
        painter.fillPath(edge, QColor("#FFFFFF"))
        if self.empty:
            painter.save()
            painter.setClipPath(edge)
            width, height = self.width(), self.height()
            sky = QLinearGradient(0, 0, width, height * .6)
            for pos, color in [(0, "#F3F8FF"), (.39, "#EBF4FF"), (.71, "#D9EEFF"), (1, "#E5E3FF")]:
                sky.setColorAt(pos, QColor(color))
            painter.fillPath(edge, sky)
            start = max(350, width * .38)
            span = width - start
            for layer, colors in enumerate((("#51C7F8", "#4268EA"), ("#435AF0", "#9058E9"),
                                             ("#13B7EB", "#0069E5"))):
                ink = QLinearGradient(start, 0, width, 0)
                ink.setColorAt(0, Qt.transparent)
                ink.setColorAt(.32, QColor(colors[0]))
                ink.setColorAt(1, QColor(colors[1]))
                painter.setPen(QPen(QBrush(ink), 1.25))
                for line in range(29):
                    v = line / 28
                    painter.setOpacity(.18 + .48 * v)
                    curve = QPainterPath()
                    for i in range(151):
                        t = i / 150
                        x = start + span * t
                        envelope = math.sin(t * 2.24) ** 1.6
                        phase = t * 8.6 - 1.5 + layer * .84 + v * 1.25
                        y = (.5 + envelope * ((.21 + .15 * v) * math.sin(phase)
                             + .061 * math.sin(phase * 2 - v * 2) + (layer - 1) * .042))
                        if i:
                            curve.lineTo(x, height * y)
                        else:
                            curve.moveTo(x, height * y)
                    painter.drawPath(curve)
            painter.restore()
        if self.dragging:
            painter.fillPath(edge, QColor(30, 116, 255, 32))
        painter.setPen(QPen(QColor("#0066D8" if self.dragging else "#D9E2EF"),
                            2.5 if self.dragging else 1))
        painter.drawPath(edge)


class Wave(QWidget):
    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.levels = []
        self.fraction = 0
        self.setFixedHeight(62)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("拖动定位，方向键快退或快进 5 秒")
        self.setAccessibleName("播放位置")
        self.setFocusPolicy(Qt.StrongFocus)
        self.duration_ms = 0

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Left, Qt.Key_Right) and self.duration_ms:
            step = 5000 / self.duration_ms
            value = self.fraction + (step if event.key() == Qt.Key_Right else -step)
            self.seek.emit(min(1., max(0., value)))
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        if not self.levels:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.hasFocus():
            p.setPen(QPen(QColor("#146BE3"), 2))
            p.drawRoundedRect(self.rect().adjusted(1,1,-1,-1), 8, 8)
        count = max(1, self.width()//5)
        for i in range(count):
            a, b = i*len(self.levels)//count, (i+1)*len(self.levels)//count
            height = 2+max(self.levels[a:max(a+1,b)])*(self.height()-6)
            p.setPen(QPen(QColor("#146BE3" if i/count <= self.fraction else "#BACBE8"), 3, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(2+i*5,31-height/2), QPointF(2+i*5,31+height/2))

    def mousePressEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.seek.emit(min(1, max(0, event.position().x()/self.width())))

    mouseMoveEvent = mousePressEvent


class CaptionSwitch(QCheckBox):
    def __init__(self):
        super().__init__("实时字幕")
        self.setFixedSize(154, 36)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("只转写开关打开期间的语音，录音始终继续")
        self.setAccessibleName("实时字幕")
        self.setChecked(True)

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor("#233956" if self.isEnabled() else "#66748A"))
        p.drawText(self.rect().adjusted(9,0,-56,0), Qt.AlignVCenter | Qt.AlignLeft,
                   "实时字幕 " + ("开" if self.isChecked() else "关"))
        if self.hasFocus():
            p.setPen(QPen(QColor("#1262CC"), 2))
            p.drawRoundedRect(self.rect().adjusted(1,1,-1,-1), 10, 10)
        p.setPen(Qt.NoPen)
        color = QColor("#0965DB" if self.isChecked() else "#79879B")
        if not self.isEnabled():
            color = QColor("#ACB6C4")
        elif self.underMouse():
            color = color.darker(115)
        p.setBrush(color)
        p.drawRoundedRect(102,6,44,24,12,12)
        p.setBrush(Qt.white)
        p.drawEllipse(125 if self.isChecked() else 105,9,18,18)


class RecordingMeter(QWidget):
    def __init__(self):
        super().__init__()
        self.levels = []
        self.setFixedSize(240,32)
        self.setAccessibleName("麦克风音量")

    def set_levels(self, values):
        self.levels = values
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for i, value in enumerate([0]*(48-len(self.levels)) + self.levels):
            h = 1 + 12 * math.sqrt(value / 32768)
            p.setPen(QPen(QColor("#186DE1" if value else "#C2CFE1"), 3, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(2+i*5,16-h), QPointF(2+i*5,16+h))
