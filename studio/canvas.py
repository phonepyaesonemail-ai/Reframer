from collections import defaultdict

import cv2
import numpy as np
from PySide6.QtCore import QPointF,QRectF,Qt,Signal
from PySide6.QtGui import QColor,QImage,QPainter,QPen,QPolygonF
from PySide6.QtWidgets import QWidget

from pipeline.geometry import clamp_pose, compose, framing_boxes, pose


def qimage(array):
    h,w = array.shape[:2]
    return QImage(array.data,w,h,array.strides[0],QImage.Format.Format_BGR888).copy()


class Monitor(QWidget):
    changing = Signal(object,int)
    changed = Signal(object,int)
    focused_box = Signal(int)

    def __init__(self,program=False):
        super().__init__()
        self.setMinimumSize(215 if program else 265,260)
        self.program = program
        self.plan,self.entry,self.source_image,self.image = None,None,None,None
        self.frame,self.dragging,self.active_box = 0,None,0
        self.controls = False
        self.signals = {}

    def present(self,pixels,image,plan,entry,frame):
        self.plan,self.entry,self.frame,self.source_image = plan,entry,frame,image
        if self.program and pixels is not None:
            self.image = qimage(compose(pixels,plan,entry,frame))
        else:
            self.image = image
        self.update()

    def fitted(self):
        if self.image is None or self.image.isNull():
            return QRectF(self.rect())
        scale = min(self.width()/self.image.width(),self.height()/self.image.height())
        w,h = self.image.width()*scale,self.image.height()*scale
        return QRectF((self.width()-w)/2,(self.height()-h)/2,w,h)

    def project(self,x,y,w,h):
        r = self.fitted()
        sx,sy = r.width()/self.plan["width"],r.height()/self.plan["height"]
        return QRectF(r.x()+x*sx,r.y()+(y+self.plan["active_y"])*sy,w*sx,h*sy)

    def rectangles(self):
        if self.image is None or not self.entry or not self.plan:
            return []
        return [self.project(*box) for box in framing_boxes(self.plan,self.entry,self.frame)]

    def paintEvent(self,event):
        p = QPainter(self)
        p.fillRect(self.rect(),QColor("#101217"))
        if self.image is None:
            p.setPen(QColor("#a5abba"))
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"No frame")
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(self.fitted(),self.image)
        if self.program or not self.plan:
            return
        bounds = self.project(0,0,self.plan["width"],self.plan["active_h"])
        p.setPen(QPen(QColor("#a3a7b6"),1,Qt.PenStyle.DashLine))
        p.drawRect(bounds)
        if self.controls and self.entry:
            shot = self.signals.get(self.entry["shot_id"])
            if shot:
                grouped = defaultdict(list)
                for kind in ("faces","objects"):
                    for d in shot[kind]:
                        if abs(d["frame"]-self.frame)<=3:
                            grouped[kind,d["id"]].append(d)
                for group in grouped.values():
                    d=min(group,key=lambda row:abs(row["frame"]-self.frame))
                    w,h=self.plan["width"],self.plan["active_h"]
                    box=self.project((d["x"]-d["w"]/2)*w,(d["y"]-d["h"]/2)*h,d["w"]*w,d["h"]*h)
                    p.setPen(QPen(QColor("#7adaad" if d.get("focus_weight",0)>.3 else "#afa0ea"),1))
                    p.drawRect(box)
                    p.drawText(box.topLeft()+QPointF(2,-2),
                               f'{d.get("cast_id",str(d["id"]))} D {d.get("depth_foreground_score",0):.2f}')
                for profile in shot.get("saliency",[])[2:3]:
                    p.setPen(QPen(QColor("#efa564"),3))
                    for peak in profile["peaks"]:
                        x=bounds.x()+bounds.width()*peak
                        p.drawLine(QPointF(x,bounds.bottom()-8),QPointF(x,bounds.bottom()))
        boxes=self.rectangles()
        for i,box in enumerate(boxes):
            color=QColor("#63dce6" if i==0 else "#ba9fff")
            p.setPen(QPen(color,2 if i==self.active_box else 1))
            p.drawRect(box)
            if len(boxes)>1:
                p.drawText(box.topLeft()+QPointF(5,16),"TOP (A)" if i==0 else "BOTTOM (B)")
            color.setAlpha(115)
            p.setPen(QPen(color,1))
            for part in (1/3,2/3):
                x,y=box.x()+box.width()*part,box.y()+box.height()*part
                p.drawLine(QPointF(x,box.top()),QPointF(x,box.bottom()))
                p.drawLine(QPointF(box.left(),y),QPointF(box.right(),y))

    def mousePressEvent(self,event):
        if self.program or event.button()!=Qt.MouseButton.LeftButton:
            return
        boxes=self.rectangles()
        if not boxes:
            return
        point=event.position()
        hits=[i for i,box in enumerate(boxes) if box.contains(point)]
        index=min(hits or range(len(boxes)),key=lambda i:(
            (boxes[i].center()-point).manhattanLength(),i!=self.active_box))
        self.active_box=index
        self.focused_box.emit(index)
        zoom=(self.entry["top_box" if index==0 else "bottom_box"]["zoom"]
              if len(boxes)==2 else pose(self.entry,self.frame)[2])
        offset=point-boxes[index].center() if hits else QPointF()
        self.dragging=(index,offset,zoom)
        self.mouseMoveEvent(event)

    def pointer_pose(self,point):
        index,offset,zoom=self.dragging
        area=self.project(0,0,self.plan["width"],self.plan["active_h"])
        center=point-offset
        x,y=(center.x()-area.x())/area.width(),(center.y()-area.y())/area.height()
        aspect=9/8 if self.entry["mode"]=="split_stack" else 9/16
        return clamp_pose(self.plan,x,y,zoom,aspect),index

    def mouseMoveEvent(self,event):
        if self.dragging is not None:
            self.changing.emit(*self.pointer_pose(event.position()))

    def mouseReleaseEvent(self,event):
        if self.dragging is not None:
            values,index=self.pointer_pose(event.position())
            self.dragging=None
            self.changed.emit(values,index)


class Timeline(QWidget):
    seek=Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(105)
        self.plan=None
        self.selected=None
        self.frame=0
        self.zoomed=False

    def bounds(self):
        if self.zoomed and self.selected is not None:
            entry=self.plan["entries"][self.selected]
            return entry["start"],entry["end"]+1
        return 0,max(self.plan["first"]+self.plan["frames"],self.plan.get("source_frames",0))

    def paintEvent(self,event):
        p=QPainter(self)
        p.fillRect(self.rect(),QColor("#171b23"))
        if self.plan is None:
            return
        start,stop=self.bounds()
        width=max(1,self.width()-12)
        scale=width/(stop-start)
        x=lambda n:6+(n-start)*scale
        fps=self.plan["fps_float"] if "fps_float" in self.plan else 30
        for entry in self.plan["entries"]:
            a,b=max(start,entry["start"]),min(stop,entry["end"]+1)
            if a>=b:
                continue
            flagged_color="#b95e57" if entry.get("qc_score",100)<=75 else "#a37c49"
            color=(flagged_color if entry["needs_review"] else "#40845e" if entry.get("approved") else
                   "#438998" if entry["mode"]=="split_stack" else "#805ba1" if entry["mode"]=="blur_fit" else
                   "#486da2" if entry.get("source")=="manual_ui" else "#455268")
            tile=QRectF(x(a),20,max(1,x(b)-x(a)-1),28)
            p.fillRect(tile,QColor(color))
            if tile.width()>24:
                p.setPen(QColor("#f1f3f8"))
                p.drawText(tile,Qt.AlignmentFlag.AlignCenter,str(entry["id"]+1))
        if self.selected is not None:
            entry=self.plan["entries"][self.selected]
            p.setBrush(QColor("#e6c389"))
            p.setPen(Qt.PenStyle.NoPen)
            for point in entry.get("keyframes",[]):
                k=x(entry["start"]+point["t_norm"]*(entry["end"]-entry["start"]))
                p.drawPolygon(QPolygonF([QPointF(k,49),QPointF(k+4,53),QPointF(k,57),QPointF(k-4,53)]))
        wave=self.plan.get("waveform",{})
        peaks=wave.get("peaks",[])
        if peaks:
            p.setPen(QPen(QColor("#719fbc"),1))
            for col in range(width):
                a=int(((start+col/scale)-self.plan["first"])*wave["hz"]/fps)
                b=int(((start+(col+1)/scale)-self.plan["first"])*wave["hz"]/fps)
                if a<len(peaks) and b>=0:
                    peak=max(peaks[max(0,a):max(0,max(a+1,b+1))],default=0.)
                    p.drawLine(QPointF(col+6,79-peak*19),QPointF(col+6,79+peak*19))
        marker=x(self.frame)
        if 0<=marker<=self.width():
            p.setPen(QPen(QColor("#f4cd8a"),2))
            p.drawLine(QPointF(marker,7),QPointF(marker,self.height()-4))

    def mousePressEvent(self,event):
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self,event):
        if event.buttons()&Qt.MouseButton.LeftButton and self.plan:
            first,stop=self.bounds()
            scale=(event.position().x()-6)/max(1,self.width()-12)
            self.seek.emit(max(first,min(stop-1,round(first+scale*(stop-first)))))
