import math
from PySide6.QtCore import Qt, QVariantAnimation, QRectF, QSize, Signal, QPointF
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QPushButton, QWidget, QLabel


PATHS = {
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


def glyph(name, color="#087F79", size=20):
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
    pix = QPixmap(128, 128)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#087F79"))
    p.drawRoundedRect(0, 0, 128, 128, 34, 34)
    for i, h in enumerate([26, 58, 84, 46, 30]):
        p.setBrush(QColor("#AAEFE2" if i in (0, 4) else "#FFFFFF"))
        p.drawRoundedRect(23+i*18, 64-h//2, 10, h, 5, 5)
    p.end()
    return pix


def label(text="", style="", icon=None, size=18, color="#087F79"):
    result = QLabel(text)
    result.setTextFormat(Qt.PlainText)
    if icon:
        result.setPixmap(glyph(icon, color, size))
    result.setStyleSheet("background:transparent;" + style)
    return result


class Button(QPushButton):
    def __init__(self, text, icon, callback, kind="outline", height=38):
        super().__init__(text)
        self.kind = kind
        self.symbol = icon
        self.setFixedHeight(height)
        self.setCursor(Qt.PointingHandCursor)
        self.setIconSize(QSize(18, 18))
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(150)
        self.anim.valueChanged.connect(self.tint)
        self.set_action(text, icon)
        self.clicked.connect(callback)

    def set_action(self, text, icon):
        self.symbol = icon
        self.setText(("  " + text) if text else "")
        self.setIcon(QIcon(glyph(icon, "#ffffff" if self.kind in ("main","danger") else "#395365", 18)))
        self.tint(0.0)

    def tint(self, amount):
        base, hover, pressed, border = {
            "main": ("#087F79", "#066B67", "#055955", "transparent"),
            "outline": ("#ffffff", "#EFF7F7", "#DFEEEE", "#D6E1E7"),
            "flat": ("#FFFFFF", "#EFF5F8", "#E2ECF0", "transparent"),
            "danger": ("#C34F50", "#AF4140", "#983C3E", "transparent")
        }[self.kind]
        a, b = QColor(base), QColor(hover)
        c = QColor(*(round(x+(y-x)*amount) for x,y in zip(a.getRgb()[:3], b.getRgb()[:3])))
        fg = "white" if self.kind in ("main","danger") else "#30485B"
        pad = 14 if self.text() else 0
        self.setStyleSheet(f"""
        QPushButton {{color:{fg};background:{c.name()};border:1px solid {border};
        border-radius:9px;padding:0 {pad}px;font-size:14px;font-weight:600;}}
        QPushButton:focus {{border:1px solid #43BDB6;}}
        QPushButton:pressed, QPushButton:checked {{background:{pressed};}}
        QPushButton:disabled {{color:#8898A6;background:#F4F6F8;border-color:#E8EDF1;}}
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
    dragging = False
    empty = True

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1,1,-1,-1)
        stroke = QPen(QColor("#178E87" if self.dragging else "#ACD6D2" if self.empty else "#DBE5EB"), 1.5 if self.dragging else 1)
        if self.empty or self.dragging:
            stroke.setDashPattern([6,5])
        p.setPen(stroke)
        p.setBrush(QColor("#DDF5F1" if self.dragging else "#F2FAFA" if self.empty else "#FFFFFF"))
        p.drawRoundedRect(r, 17, 17)
        if self.empty:
            # Two quiet clusters of bars frame the import controls.
            for mirror in (False, True):
                n = max(1, int((self.width()/2-206)/7))
                for i in range(n):
                    t = i/n
                    strength = math.sin(math.pi*t)**1.6
                    h = 2+strength*(25+63*(.5+.5*math.sin(i*17.7+mirror)))*(.7+.3*math.sin(i*.7))
                    c = QColor("#56BDB2" if not mirror else "#68AEC6")
                    c.setAlpha(int(32+90*strength))
                    x = 18+i*7
                    if mirror:
                        x = self.width()-x
                    y = self.height()/2
                    p.setPen(QPen(c, 3, Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(x,y-h/2),QPointF(x,y+h/2))


class Wave(QWidget):
    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.levels = []
        self.fraction = 0
        self.setFixedHeight(62)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("点击或拖动定位播放位置")

    def paintEvent(self, event):
        if not self.levels:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        count = max(1, self.width()//5)
        for i in range(count):
            a, b = i*len(self.levels)//count, (i+1)*len(self.levels)//count
            height = 2+max(self.levels[a:max(a+1,b)])*(self.height()-6)
            p.setPen(QPen(QColor("#088980" if i/count <= self.fraction else "#ABCFD3"), 3, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(2+i*5,31-height/2), QPointF(2+i*5,31+height/2))

    def mousePressEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.seek.emit(min(1, max(0, event.position().x()/self.width())))

    mouseMoveEvent = mousePressEvent
