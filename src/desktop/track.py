"""Scrollable subtitle timeline. Drag previews are committed as one undo step."""
from bisect import bisect_right
from dataclasses import replace
from PySide6.QtCore import Qt, QRect, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QWidget
from ..subtitles import stamp


class Track(QWidget):
    seek = Signal(int)
    select = Signal(int)
    pause = Signal()

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.span = min(30000, model.duration)
        self.offset = self.ms = 0
        self.drag = None
        self.setFixedHeight(73)
        self.setMouseTracking(True)
        self.setAccessibleName("字幕时间轴")
        self.setToolTip("拖动两端调整时间，拖动中间平移字幕。滚轮平移，Ctrl + 滚轮缩放。")
        model.changed.connect(self.update_rows)

    def update_rows(self, *_):
        self.drag = None
        self.update()

    def follow(self, ms):
        self.ms = ms
        if not self.drag and not self.offset <= ms < self.offset+self.span:
            self.pan(ms-self.span//4)
        self.update()

    def pan(self, offset):
        self.offset = max(0,min(offset,self.model.duration-self.span))
        self.update()

    def zoom(self, factor, anchor=None):
        if self.drag:
            return
        if anchor is None:
            anchor = self.ms if self.offset <= self.ms <= self.offset+self.span else self.offset+self.span//2
        old = self.span
        self.span = min(self.model.duration, max(500, round(old*factor)))
        self.pan(round(anchor-(anchor-self.offset)*self.span/old))

    def time_at(self, x):
        return max(0,min(self.model.duration, self.offset+round(x*self.span/self.width())))

    def pixel(self, ms):
        return round((ms-self.offset)*self.width()/self.span)

    def wheelEvent(self, event):
        if self.drag:
            return
        delta = event.angleDelta().y() or event.angleDelta().x()
        if event.modifiers() & Qt.ControlModifier:
            self.zoom(0.75 if delta>0 else 1.333, self.time_at(event.position().x()))
        else:
            self.pan(self.offset-round(delta*self.span/720))

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#FFFFFF"))
        f = p.font()
        f.setPixelSize(12)
        p.setFont(f)
        step = next(t for t in (100,200,500,1000,2000,5000,10000,30000,60000,120000,300000,600000,3600000,86400000)
                    if t*self.width() >= self.span*100 or t==86400000)
        p.setPen(QColor("#546883"))
        for t in range(((self.offset+step-1)//step)*step,self.offset+self.span,step):
            p.drawText(self.pixel(t)+3,16,stamp(t) if step<1000 else stamp(t)[:-4])
            p.drawLine(self.pixel(t),18,self.pixel(t),24)
        cues = self.model.cues
        for i in range(max(0,bisect_right(self.model.starts,self.offset)-1),len(cues)):
            c = self.drag[3] if self.drag and i==self.drag[0] else cues[i]
            if c.start > self.offset+self.span:
                break
            left,right = self.pixel(c.start),self.pixel(c.end)
            rect = QRect(max(-8,left),26,max(2,min(self.width()+8,right)-max(-8,left)-1),40)
            active = i == self.model.active or (self.drag and i==self.drag[0])
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#1966C8" if active else "#E3EEFF"))
            p.drawRoundedRect(rect,5,5)
            if rect.width()>16:
                p.setPen(QColor("#FFFFFF" if active else "#184980"))
                for x in (left+4,right-5):
                    p.drawLine(x,40,x,52)
                text = c.text.replace("\n"," ")
                if self.drag and i == self.drag[0]:
                    text = stamp(c.start)+" – "+stamp(c.end)
                p.drawText(rect.adjusted(8,0,-8,0),Qt.AlignCenter,
                           p.fontMetrics().elidedText(text,Qt.ElideRight,rect.width()-16))
        p.fillRect(self.pixel(self.ms)-1,0,2,self.height(),QColor("#D54B32"))
        p.end()

    def hit(self, x):
        ms = self.time_at(x)
        i = bisect_right(self.model.starts,ms)-1
        if i<0 or self.model.cues[i].end<ms:
            return -1,None
        c = self.model.cues[i]
        a,b = self.pixel(c.start),self.pixel(c.end)
        handle = min(8,(b-a)/3)
        return i, ("start" if x-a<=handle else "end" if b-x<=handle else "move")

    def mousePressEvent(self, event):
        if event.button()!=Qt.LeftButton:
            return
        self.pause.emit()
        x = event.position().x()
        i, edge = self.hit(x)
        if i<0:
            self.seek.emit(self.time_at(x))
            return
        self.select.emit(i)
        self.drag = (i,edge,x,self.model.cues[i])

    def mouseMoveEvent(self, event):
        x = event.position().x()
        if not self.drag:
            _, edge = self.hit(x)
            self.setCursor(Qt.SizeHorCursor if edge in ("start","end") else
                           Qt.OpenHandCursor if edge else Qt.PointingHandCursor)
            return
        i,edge,origin,_ = self.drag
        cues = self.model.cues
        c = cues[i]
        delta = round((x-origin)*self.span/self.width()) if abs(x-origin)>=3 else 0
        low = cues[i-1].end if i else 0
        high = cues[i+1].start if i+1<len(cues) else self.model.duration
        length = c.end-c.start
        minimum = min(50,length)
        if edge == "start":
            result = replace(c,start=max(low,min(c.end-minimum,c.start+delta)))
        elif edge == "end":
            result = replace(c,end=min(high,max(c.start+minimum,c.end+delta)))
        else:
            start = max(low,min(high-length,c.start+delta))
            result = replace(c,start=start,end=start+length)
        self.drag = (i,edge,origin,result)
        self.update()

    def mouseReleaseEvent(self, event):
        if not self.drag or event.button()!=Qt.LeftButton:
            return
        self.mouseMoveEvent(event)
        i,edge,_,c = self.drag
        self.drag = None
        if c != self.model.cues[i]:
            self.model.apply(i,1,[c])
            self.seek.emit(c.end-1 if edge=="end" else c.start)
        else:
            self.seek.emit(self.time_at(event.position().x()))
        self.update()
