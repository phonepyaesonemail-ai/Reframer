import sys
from collections import OrderedDict
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PySide6.QtCore import QSignalBlocker,QThread,QUrl,Qt,Signal
from PySide6.QtGui import QImage,QKeySequence,QShortcut
from PySide6.QtMultimedia import QAudioOutput,QMediaPlayer,QVideoSink
from PySide6.QtWidgets import (QApplication,QButtonGroup,QCheckBox,QComboBox,QGridLayout,QHBoxLayout,QLabel,QListWidget,
                               QListWidgetItem,QMainWindow,QProgressBar,QPushButton,QSlider,
                               QSplitter,QTabBar,QVBoxLayout,QWidget)

from pipeline.geometry import clamp_pose,pose
from pipeline.media import read
from pipeline.render import RenderCancelled,render

from .canvas import Monitor,Timeline,qimage
from .project import Project,normalized,set_keyframe


STYLE = """
QMainWindow, QWidget { background:#20242d; color:#edf0f6; font-family:'Segoe UI'; font-size:13px }
QPushButton, QComboBox { background:#2d3543; padding:5px 8px; border:1px solid #475369; border-radius:4px }
QPushButton:hover { background:#3c4a60 }
QPushButton:checked { background:#3b5a66 }
QPushButton:disabled { color:#8090a1 }
QListWidget { background:#181c24; border:1px solid #384352; border-radius:4px }
QListWidget::item { padding:6px }
QListWidget::item:selected, QTabBar::tab:selected { background:#38536a }
QTabBar::tab { padding:6px; background:#2d3543 }
QSplitter::handle { background:#2c3442 }
QProgressBar { background:#181c24; border:1px solid #475369; text-align:center }
QProgressBar::chunk { background:#568997 }
"""


class RenderWorker(QThread):
    progressed = Signal(int,int)
    result = Signal(str)

    def __init__(self,plan,output,parent=None):
        super().__init__(parent)
        self.plan,self.output=plan,output
        self.cancelled=Event()

    def run(self):
        try:
            render(self.plan,self.output,progress=self.progressed.emit,cancel=self.cancelled)
        except RenderCancelled:
            self.result.emit("Render cancelled.")
        except Exception as exc:
            self.result.emit(f"Render failed: {exc}")
        else:
            self.result.emit(f"Rendered {self.output}")


class StudioWindow(QMainWindow):
    def __init__(self,path):
        super().__init__()
        self.project=Project(path)
        self.source=Path(self.project.plan["source"])
        self.fps=float(Fraction(self.project.plan["fps"]))
        self.frame=self.project.plan["first"]
        self.selected=0
        self.loop=False
        self.loop_range=None
        self.pixels,self.image,self.draft=None,None,None
        self.worker=None
        self.buffer=OrderedDict()
        self.capture=cv2.VideoCapture(str(self.source))
        self.next_frame=None
        self.player=QMediaPlayer(self)
        self.audio=QAudioOutput(self)
        self.sink=QVideoSink(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoSink(self.sink)
        self.player.errorOccurred.connect(lambda _,detail:self.statusBar().showMessage(detail))
        self.player.playbackStateChanged.connect(self.playback_state)
        self.player.positionChanged.connect(self.position_changed)
        self.sink.videoFrameChanged.connect(self.live_frame)
        self.setWindowTitle(f"Reframer Pro Studio  •  {self.source.name}")
        self.resize(1510,875)
        self.setStyleSheet(STYLE)
        self.build()
        self.player.setSource(QUrl.fromLocalFile(str(self.source.resolve())))
        self.refresh()
        self.select(next((i for i,e in enumerate(self.project.entries) if e["needs_review"]),0))
        self.refresh()

    def button(self, label,callback,layout=None):
        button=QPushButton(label)
        button.clicked.connect(callback)
        if layout is not None:
            layout.addWidget(button)
        return button

    def column(self,parent,name):
        widget=QWidget()
        layout=QVBoxLayout(widget)
        layout.setContentsMargins(8,7,8,7)
        layout.addWidget(QLabel(f"<b>{name}</b>"))
        parent.addWidget(widget)
        return layout

    def build(self):
        central=QWidget()
        main=QVBoxLayout(central)
        self.setCentralWidget(central)
        splitter=QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(splitter,1)
        left=self.column(splitter,"Shots")
        self.quantity=QLabel()
        left.addWidget(self.quantity)
        self.tabs=QTabBar()
        self.tabs.addTab("Flagged Only")
        self.tabs.addTab("All Shots")
        self.tabs.currentChanged.connect(self.refresh)
        left.addWidget(self.tabs)
        filters=QGridLayout()
        self.flag_filter="All reasons"
        self.filter_buttons=QButtonGroup(self)
        for i,(label,reason) in enumerate([("All reasons","All reasons"),("Empty risk","EMPTY_RISK"),
                    ("Small subject","WIDE_SMALL_SUBJECT"),("Edge clip","EDGE_CLIP"),
                    ("Low confidence","LOW_CONF"),("Manual","MANUAL"),("Fast pan","FAST_PAN")]):
            button=self.button(label,lambda checked=False,r=reason:self.filter(r))
            button.setCheckable(True)
            button.setChecked(i==0)
            self.filter_buttons.addButton(button)
            filters.addWidget(button,i//2,i%2)
        left.addLayout(filters)
        self.shots=QListWidget()
        self.shots.currentItemChanged.connect(self.select_row)
        left.addWidget(self.shots,1)
        source=self.column(splitter,"Source")
        self.overlay=QCheckBox("Tracks, depth and saliency")
        source.addWidget(self.overlay)
        self.source_monitor=Monitor()
        source.addWidget(self.source_monitor,1)
        self.overlay.toggled.connect(self.overlays)
        self.source_monitor.changing.connect(self.draft_pose)
        self.source_monitor.changed.connect(self.commit_pose)
        self.source_monitor.focused_box.connect(self.focus_box)
        tracks=self.project.path.with_name("tracks_v3.json")
        if tracks.is_file():
            self.source_monitor.signals=dict(enumerate(read(tracks)["shots"]))
        program=self.column(splitter,"Program  •  9:16")
        self.position=QLabel()
        program.addWidget(self.position)
        self.program_monitor=Monitor(program=True)
        program.addWidget(self.program_monitor,1)
        inspector=self.column(splitter,"Shot inspector")
        self.details=QLabel()
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        inspector.addWidget(self.details)
        self.button("Crop",lambda:self.mode("crop"),inspector)
        self.button("Blur-Fit  5",lambda:self.mode("blur_fit"),inspector)
        self.button("Manual Split-Stack  4",lambda:self.mode("split_stack"),inspector)
        self.box_select=QComboBox()
        self.box_select.addItems(["Top A","Bottom B"])
        self.box_select.currentIndexChanged.connect(self.focus_box)
        inspector.addWidget(self.box_select)
        self.zoom_label=QLabel()
        inspector.addWidget(self.zoom_label)
        self.zoom=QSlider(Qt.Orientation.Horizontal)
        self.zoom.setRange(100,140)
        self.zoom.valueChanged.connect(self.zoom_changed)
        self.zoom.sliderReleased.connect(self.zoom_commit)
        inspector.addWidget(self.zoom)
        self.interpolation=QComboBox()
        self.interpolation.addItems(["Static","Linear","Ease-In-Out"])
        self.interpolation.currentIndexChanged.connect(self.set_interpolation)
        inspector.addWidget(self.interpolation)
        inspector.addWidget(QLabel("Keyframes   ·   Time / X / Y / Zoom"))
        self.keys=QListWidget()
        self.keys.setMaximumHeight(135)
        self.keys.itemDoubleClicked.connect(self.key_seek)
        inspector.addWidget(self.keys,1)
        self.button("Add / Update  K",self.add_key,inspector)
        keys=QHBoxLayout()
        self.button("Delete",self.delete_key,keys)
        self.button("Clear",self.clear_keys,keys)
        inspector.addLayout(keys)
        self.button("Split at Playhead  S",self.split,inspector)
        self.button("Merge with Next",self.merge,inspector)
        self.button("Reset Shot to AI Plan",self.reset,inspector)
        self.button("Approve Shot  Space",self.approve,inspector)
        splitter.setSizes([235,485,345,250])
        toolbar=QHBoxLayout()
        self.play_button=self.button("Play  P",self.toggle_play,toolbar)
        self.loop_button=self.button("Loop Shot  L",self.toggle_loop,toolbar)
        self.loop_button.setCheckable(True)
        self.button("◀ Frame",lambda:self.step(-1),toolbar)
        self.button("Frame ▶",lambda:self.step(1),toolbar)
        self.button("Prev Flagged",lambda:self.find_flag(-1),toolbar)
        self.button("Next Flagged",lambda:self.find_flag(1),toolbar)
        self.button("Undo",lambda:self.history(True),toolbar)
        self.button("Redo",lambda:self.history(False),toolbar)
        self.zoom_timeline=self.button("Zoom to Shot",self.timeline_zoom,toolbar)
        self.zoom_timeline.setCheckable(True)
        toolbar.addStretch()
        self.render_button=self.button("Render Final 9:16 MP4",self.start_render,toolbar)
        self.cancel_button=self.button("Cancel",self.cancel_render,toolbar)
        self.cancel_button.setEnabled(False)
        main.addLayout(toolbar)
        self.timeline=Timeline()
        self.timeline.seek.connect(self.seek)
        main.addWidget(self.timeline)
        self.progress=QProgressBar()
        self.progress.hide()
        main.addWidget(self.progress)
        self.shortcuts=[]
        actions={"1":lambda:self.recenter(.25),"2":lambda:self.recenter(.5),"3":lambda:self.recenter(.75),
                 "4":lambda:self.mode("split_stack"),"5":lambda:self.mode("blur_fit"),
                 "Space":self.approve,"P":self.toggle_play,"L":self.toggle_loop,
                 ",":lambda:self.step(-1),".":lambda:self.step(1),
                 "[":lambda:self.step(-1),"]":lambda:self.step(1),
                 "K":self.add_key,"S":self.split,"Ctrl+Z":lambda:self.history(True),
                 "Ctrl+Y":lambda:self.history(False),"Up":lambda:self.navigate(-1),
                 "Down":lambda:self.navigate(1)}
        for key,callback in actions.items():
            shortcut=QShortcut(QKeySequence(key),self)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)

    def timecode(self,frame):
        whole=int(frame/self.fps)
        return f"{whole//3600:02}:{whole//60%60:02}:{whole%60:02}:{max(0,round(frame-whole*self.fps)):02}"

    def visible_indexes(self):
        reason=self.flag_filter
        return [i for i,e in enumerate(self.project.entries)
                if (self.tabs.currentIndex()==1 or e["needs_review"] or reason=="MANUAL")
                and (reason=="All reasons" or reason=="MANUAL" and e.get("source")=="manual_ui"
                     or reason in e.get("qc_flags",[]))]

    def filter(self,reason):
        self.flag_filter=reason
        self.refresh()

    def refresh(self,*_):
        entries=self.project.entries
        current=self.current()
        self.loop_range=(current["start"],current["end"]+1) if self.loop and current else None
        flagged=sum(e["needs_review"] for e in entries)
        self.quantity.setText(f"Flagged Remaining  {flagged} / {len(entries)}")
        self.tabs.setTabText(0,f"Flagged Only ({flagged})")
        self.tabs.setTabText(1,f"All Shots ({len(entries)})")
        with QSignalBlocker(self.shots):
            self.shots.clear()
            for i in self.visible_indexes():
                e=entries[i]
                layout={"crop":"CROP","blur_fit":"BLUR","split_stack":"SPLIT"}[e["mode"]]
                intent=e.get("direction",{}).get("shot_intent","")
                badge=e.get("flag_reason") or ("✓ Approved" if e.get("approved") else
                                              "MANUAL" if e.get("source")=="manual_ui" else "")
                duration=(e["end"]-e["start"]+1)/self.fps
                label=(f'{i+1:03}   {self.timecode(e["start"])}–{self.timecode(e["end"])}   {duration:.2f}s\n'
                       f'{layout}   QC {e.get("qc_score",0)}   {intent}   {badge}')
                item=QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole,i)
                self.shots.addItem(item)
                if i==self.selected:
                    self.shots.setCurrentItem(item)
        self.inspect()
        self.present()

    def select_row(self,item,_):
        if item:
            self.select(item.data(Qt.ItemDataRole.UserRole))

    def select(self,index):
        self.selected=index
        entry=self.project.entries[index]
        self.loop_range=(entry["start"],entry["end"]+1) if self.loop else None
        self.seek(entry["start"])

    def current(self):
        return None if self.selected is None else self.project.entries[self.selected]

    def inspect(self):
        e=self.current()
        self.keys.clear()
        self.box_select.setVisible(bool(e and e["mode"]=="split_stack"))
        self.zoom.setEnabled(bool(e and e["mode"]!="blur_fit"))
        self.interpolation.setEnabled(bool(e and e["mode"]=="crop"))
        if not e:
            self.details.setText("Outside the planned range")
            return
        direction=e.get("direction",{})
        flags=", ".join(e.get("qc_flags",[]))
        self.details.setText("\n".join(filter(None,(
            direction.get("shot_intent","").replace("_"," ").title(),
            direction.get("reason"),f"QC {e.get('qc_score',0)}  {flags}",
            "Approved" if e.get("approved") else ""))))
        with QSignalBlocker(self.interpolation):
            self.interpolation.setCurrentIndex(("static","linear","ease_in_out").index(e.get("interpolation","static")))
        self.inspect_zoom()
        for point in e.get("keyframes",[]):
            self.keys.addItem("  ".join(f"{point[k]:.3f}" for k in ("t_norm","x","y","zoom")))

    def inspect_zoom(self):
        e=self.current()
        if e is None:
            return
        zoom=self.active_values()[2]
        self.zoom_label.setText(f"Zoom  {zoom:.2f}×")
        with QSignalBlocker(self.zoom):
            self.zoom.setValue(round(zoom*100))

    def present(self):
        e=self.draft or self.current() or dict(mode="crop",x=.5,y=.5,zoom=1.)
        plan=self.project.plan
        self.source_monitor.present(self.pixels,self.image,plan,e,self.frame)
        self.program_monitor.present(self.pixels,self.image,plan,e,self.frame)
        suffix="" if self.current() is not None else "  •  Outside plan"
        self.position.setText(self.timecode(self.frame)+suffix)
        self.timeline.plan={**plan,"fps_float":self.fps}
        self.timeline.frame,self.timeline.selected=self.frame,self.selected
        self.timeline.update()

    def choose_frame(self,frame):
        self.frame=frame
        selected=self.project.at(frame)
        if self.selected!=selected:
            self.selected=selected
            self.refresh()
        else:
            self.present()

    def seek(self,frame):
        self.player.pause()
        total=self.project.plan.get("source_frames",self.project.plan["first"]+self.project.plan["frames"])
        frame=max(0,min(total-1,int(frame)))
        self.player.setPosition(round(frame/self.fps*1000))
        image=self.buffer.get(frame)
        if image is None:
            if self.next_frame!=frame:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,image=self.capture.read()
            if not ok:
                self.statusBar().showMessage(f"Could not read frame {frame}")
                return
            self.next_frame=frame+1
            self.buffer[frame]=image
            if len(self.buffer)>4:
                self.buffer.popitem(last=False)
        self.pixels,self.image=image,qimage(image)
        self.draft=None
        self.choose_frame(frame)

    def step(self,delta):
        self.seek(self.frame+delta)

    def live_frame(self,video):
        if self.player.playbackState()!=QMediaPlayer.PlaybackState.PlayingState or not video.isValid():
            return
        image=video.toImage().convertToFormat(QImage.Format.Format_BGR888)
        if image.isNull():
            return
        converted=np.frombuffer(image.bits(),np.uint8).reshape(image.height(),image.bytesPerLine())
        self.pixels=np.ascontiguousarray(converted[:,:image.width()*3].reshape(image.height(),image.width(),3))
        self.image=image
        us=video.startTime()
        frame=round(us*self.fps/1_000_000) if us>=0 else round(self.player.position()*self.fps/1000)
        if self.loop_range and not self.loop_range[0]<=frame<self.loop_range[1]:
            if frame>=self.loop_range[1]:
                self.player.setPosition(round(self.loop_range[0]/self.fps*1000))
            return
        self.choose_frame(frame)

    def position_changed(self,milliseconds):
        if self.loop_range and self.player.playbackState()==QMediaPlayer.PlaybackState.PlayingState:
            start,stop=self.loop_range
            if milliseconds>=round(stop/self.fps*1000):
                self.player.setPosition(round(start/self.fps*1000))

    def playback_state(self,state):
        self.play_button.setText("Pause  P" if state==QMediaPlayer.PlaybackState.PlayingState else "Play  P")

    def toggle_play(self):
        if self.player.playbackState()==QMediaPlayer.PlaybackState.PlayingState:
            self.seek(self.frame)
        else:
            self.player.setPosition(round(self.frame/self.fps*1000))
            self.player.play()

    def toggle_loop(self):
        self.loop=not self.loop
        self.loop_button.setChecked(self.loop)
        e=self.current()
        self.loop_range=(e["start"],e["end"]+1) if self.loop and e else None

    def overlays(self,enabled):
        self.source_monitor.controls=enabled
        self.source_monitor.update()

    def focus_box(self,index):
        self.source_monitor.active_box=index
        with QSignalBlocker(self.box_select):
            self.box_select.setCurrentIndex(index)
        self.inspect_zoom()
        self.source_monitor.update()

    def active_values(self):
        entry=self.draft or self.current()
        if entry["mode"]=="split_stack":
            p=entry["top_box" if self.source_monitor.active_box==0 else "bottom_box"]
            return p["x"],p["y"],p["zoom"]
        return pose(entry,self.frame)

    def set_pose(self,entry,values,index):
        if entry["mode"]=="split_stack":
            entry["top_box" if index==0 else "bottom_box"]=dict(zip(("x","y","zoom"),values))
        elif entry.get("interpolation")!="static" and entry.get("keyframes"):
            set_keyframe(entry,self.frame,values)
        else:
            entry.update(zip(("x","y","zoom"),values))

    def draft_pose(self,values,index):
        if self.current() is None:
            return
        if self.player.playbackState()==QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        self.draft=deepcopy(self.current())
        self.set_pose(self.draft,values,index)
        self.present()

    def commit_pose(self,values,index):
        if self.selected is None:
            return
        self.project.update(self.selected,lambda e:self.set_pose(e,values,index))
        self.draft=None
        self.refresh()

    def zoom_values(self,value):
        e=self.current()
        x,y,_=self.active_values()
        return clamp_pose(self.project.plan,x,y,value/100,9/8 if e["mode"]=="split_stack" else 9/16)

    def zoom_commit(self):
        if self.current():
            self.commit_pose(self.zoom_values(self.zoom.value()),self.source_monitor.active_box)

    def zoom_changed(self,value):
        self.zoom_label.setText(f"Zoom  {value/100:.2f}×")
        if not self.current() or self.current()["mode"]=="blur_fit":
            return
        if self.zoom.isSliderDown():
            self.draft_pose(self.zoom_values(value),self.source_monitor.active_box)
        else:
            self.zoom_commit()

    def recenter(self,x):
        if self.selected is None:
            return
        if self.current()["mode"]=="blur_fit":
            self.project.set_mode(self.selected,"crop")
        _,y,z=self.active_values()
        aspect=9/8 if self.current()["mode"]=="split_stack" else 9/16
        self.commit_pose(clamp_pose(self.project.plan,x,y,z,aspect),self.source_monitor.active_box)

    def mode(self,mode):
        if self.selected is None:
            return
        self.project.set_mode(self.selected,"crop" if self.current()["mode"]==mode else mode)
        self.refresh()

    def set_interpolation(self,i):
        if self.selected is not None:
            self.project.update(self.selected,lambda e:e.update(
                interpolation=("static","linear","ease_in_out")[i]))
            self.refresh()

    def add_key(self):
        e=self.current()
        if e and e["mode"]=="crop":
            p=self.active_values()
            self.project.update(self.selected,lambda row:set_keyframe(row,self.frame,p))
            self.refresh()

    def key_seek(self,item):
        e=self.current()
        if e:
            point=e["keyframes"][self.keys.row(item)]
            self.seek(e["start"]+round((e["end"]-e["start"])*point["t_norm"]))

    def delete_key(self):
        row=self.keys.currentRow()
        if self.current() and row>=0:
            self.project.update(self.selected,lambda e:e["keyframes"].pop(row))
            self.refresh()

    def clear_keys(self):
        if self.current():
            x,y,zoom=self.active_values()
            self.project.update(self.selected,lambda e:e.update(keyframes=[],interpolation="static",
                                                                 x=x,y=y,zoom=zoom))
            self.refresh()

    def split(self):
        if self.current() and self.project.split(self.selected,self.frame):
            self.selected=self.project.at(self.frame)
            self.refresh()

    def merge(self):
        if self.current() and self.project.merge(self.selected):
            self.refresh()

    def reset(self):
        if self.current():
            self.project.reset(self.selected)
            self.selected=self.project.at(self.frame)
            self.refresh()

    def approve(self):
        if self.selected is None:
            return
        index=self.selected
        self.project.update(index,lambda e:e.update(needs_review=False,approved=True,flag_reason=None),
                            manual=False)
        self.refresh()
        if self.tabs.currentIndex()==0:
            self.find_flag(1)

    def find_flag(self,delta):
        sequence=[i for i,e in enumerate(self.project.entries) if e["needs_review"]]
        if sequence:
            index=self.selected if self.selected is not None else -1
            order=sequence if delta>0 else sequence[::-1]
            target=next((i for i in order if (i-index)*delta>0),order[0])
            self.select(target)
            self.refresh()

    def navigate(self,delta):
        indexes=self.visible_indexes()
        if indexes:
            origin=indexes.index(self.selected) if self.selected in indexes else (-1 if delta>0 else len(indexes))
            self.select(indexes[max(0,min(len(indexes)-1,origin+delta))])

    def history(self,undo=True):
        if self.project.history(undo):
            self.selected=self.project.at(self.frame)
            self.refresh()

    def timeline_zoom(self):
        self.timeline.zoomed=self.zoom_timeline.isChecked()
        self.zoom_timeline.setText("Fit Movie" if self.timeline.zoomed else "Zoom to Shot")
        self.timeline.update()

    def start_render(self):
        if self.worker and self.worker.isRunning():
            return
        self.player.pause()
        self.worker=RenderWorker(deepcopy(self.project.plan),
                                 self.project.path.with_name("vertical_v3.mp4"),self)
        self.worker.progressed.connect(self.render_progress)
        self.worker.result.connect(self.render_finished)
        self.render_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.show()
        self.progress.setValue(0)
        self.worker.start()

    def render_progress(self,done,count):
        self.progress.setMaximum(count)
        self.progress.setValue(done)

    def cancel_render(self):
        if self.worker:
            self.worker.cancelled.set()
            self.statusBar().showMessage("Cancelling render…")

    def render_finished(self,message):
        self.statusBar().showMessage(message)
        self.render_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress.hide()

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            self.cancel_render()
            event.ignore()
            return
        self.player.stop()
        self.capture.release()
        event.accept()


def launch(path):
    app=QApplication.instance() or QApplication(sys.argv[:1])
    window=StudioWindow(path)
    window.show()
    app.exec()
