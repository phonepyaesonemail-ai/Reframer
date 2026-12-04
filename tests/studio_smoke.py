"""Run from the repository with QT_QPA_PLATFORM=offscreen."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
from PySide6.QtCore import QPoint,Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from pipeline.geometry import compose,framing_boxes
from pipeline.media import read,save,streams
from studio.app import StudioWindow
from studio.project import trim_path


def until(condition,seconds):
    stop=monotonic()+seconds
    while not condition() and monotonic()<stop:
        QTest.qWait(25)
    assert condition(),"Timed out waiting for Qt"


def drag(monitor,index,dx,dy):
    origin=monitor.rectangles()[index].center().toPoint()
    destination=origin+QPoint(dx,dy)
    QTest.mousePress(monitor,Qt.MouseButton.LeftButton,pos=origin)
    QTest.mouseMove(monitor,destination)
    QTest.mouseRelease(monitor,Qt.MouseButton.LeftButton,pos=destination)


def main():
    folder=Path("work/test_15m")
    path=folder/"reframe_plan.json"
    plan=read(path)
    errors=[]
    sys.excepthook=lambda *args:errors.append(str(args[1]))
    app=QApplication([])
    window=StudioWindow(path)
    window.show()
    QTest.qWait(100)
    assert window.shots.count()==sum(e["needs_review"] for e in plan["entries"])
    window.tabs.setCurrentIndex(1)
    assert window.shots.count()==len(plan["entries"])
    assert read(path)==plan
    window.close()

    with TemporaryDirectory(dir=folder) as temp:
        root=Path(temp)
        path=root/"reframe_plan.json"
        anchor=next(e for e in plan["entries"] if e["end"]-e["start"]>=90)
        first=anchor["start"]
        shot=trim_path(anchor,first,first+89)
        shot.update(id=0,mode="crop",x=.5,y=.5,zoom=1.,keyframes=[],interpolation="static",
                    needs_review=True)
        trial={**plan,"first":first,"frames":90,"entries":[shot]}
        save(path,trial)
        edit=StudioWindow(path)
        media_errors=[]
        edit.player.errorOccurred.connect(lambda code,detail:media_errors.append(detail))
        edit.audio.setMuted(True)
        edit.show()
        edit.tabs.setCurrentIndex(1)
        until(lambda:edit.player.hasVideo() and edit.player.hasAudio(),10)
        edit.toggle_play()
        until(lambda:edit.frame>=first+6,12)
        assert abs(edit.player.position()/1000-edit.frame/edit.fps)<.7
        edit.toggle_play()
        edit.toggle_loop()
        edit.seek(first+84)
        edit.toggle_play()
        until(lambda:first<=edit.frame<first+20,10)
        edit.toggle_play()
        edit.toggle_loop()
        edit.seek(first+10)
        edit.step(1)
        assert edit.frame==first+11 and edit.next_frame==first+12
        edit.step(-1)
        assert edit.frame==first+10

        edit.zoom.setValue(123)
        drag(edit.source_monitor,0,27,10)
        moved=read(path)["entries"][0]
        assert abs(moved["x"]-.5)>.015 and abs(moved["y"]-.5)>.015 and moved["zoom"]==1.23
        assert moved["source"]=="manual_ui"
        image=edit.program_monitor.image
        canvas=np.frombuffer(image.bits(),np.uint8).reshape(image.height(),image.bytesPerLine())
        canvas=canvas[:,:image.width()*3].reshape(image.height(),image.width(),3)
        assert np.array_equal(canvas,compose(edit.pixels,edit.project.plan,moved,edit.frame))
        edit.add_key()
        edit.seek(first+24)
        drag(edit.source_monitor,0,-18,-9)
        edit.set_interpolation(2)
        points=read(path)["entries"][0]["keyframes"]
        assert len(points)==2 and points[0]["x"]!=points[1]["x"]
        assert read(path)["entries"][0]["interpolation"]=="ease_in_out"
        edit.seek(first+32)
        edit.split()
        assert read(path)["entries"][0]["end"]==first+31
        edit.history(True)
        assert len(read(path)["entries"])==1
        edit.history(False)
        assert len(read(path)["entries"])==2
        edit.mode("split_stack")
        edit.zoom.setValue(125)
        drag(edit.source_monitor,0,-8,12)
        edit.focus_box(1)
        edit.zoom.setValue(131)
        drag(edit.source_monitor,1,11,-11)
        pair=read(path)["entries"][1]
        assert pair["mode"]=="split_stack" and pair["source"]=="manual_ui"
        assert pair["top_box"]["zoom"]==1.25 and pair["bottom_box"]["zoom"]==1.31
        assert pair["top_box"]!=pair["bottom_box"]
        for x,y,w,h in framing_boxes(plan,pair,pair["start"]):
            assert 0<=x<x+w<=plan["width"] and 0<=y<y+h<=plan["active_h"]
        edit.seek(first+64)
        edit.split()
        edit.mode("blur_fit")
        edit.approve()
        assert [e["mode"] for e in read(path)["entries"]]==["crop","split_stack","blur_fit"]
        edit.start_render()
        until(lambda:not edit.worker.isRunning(),130)
        output=root/"vertical_v3.mp4"
        assert output.is_file(),edit.statusBar().currentMessage()
        video,audio=streams(output)
        assert video["nb_frames"]=="90" and audio["codec_name"]=="aac"
        a=cv2.VideoCapture(plan["source"])
        b=cv2.VideoCapture(str(output))
        edited=read(path)
        for e in edited["entries"]:
            a.set(cv2.CAP_PROP_POS_FRAMES,e["start"])
            b.set(cv2.CAP_PROP_POS_FRAMES,e["start"]-first)
            aa,image=a.read()
            bb,program=b.read()
            assert aa and bb
            thumbnail=lambda pixels:cv2.resize(pixels,(54,96),interpolation=cv2.INTER_AREA).astype(np.float32)
            assert np.abs(thumbnail(program)-thumbnail(compose(image,edited,e,e["start"]))).mean()<12
        a.release()
        b.release()
        stats = output.stat()
        edit.start_render()
        edit.cancel_render()
        until(lambda:not edit.worker.isRunning(),20)
        assert output.stat().st_mtime_ns==stats.st_mtime_ns
        assert not errors and not media_errors,(errors,media_errors)
        assert read(folder/"reframe_plan.json")==plan
        edit.close()
        app.processEvents()
    print("Offscreen Studio passed: filters, multimedia playback/audio stream, frame steps, drags, "
          "keyframes, split, undo/redo, manual stack, and QThread render.",flush=True)


if __name__=="__main__":
    main()
