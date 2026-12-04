from bisect import bisect_right
from copy import deepcopy

from pipeline.geometry import clamp_pose, pose
from pipeline.media import read, save


def normalized(entry, frame):
    return (frame-entry["start"])/max(1,entry["end"]-entry["start"])


def set_keyframe(entry, frame, values):
    t = normalized(entry,frame)
    points = [p for p in entry.get("keyframes",[]) if abs(p["t_norm"]-t)>1e-8]
    points.append(dict(zip(("t_norm","x","y","zoom"),(t,*values))))
    entry["keyframes"] = sorted(points,key=lambda p:p["t_norm"])
    if entry.get("interpolation")=="static":
        entry["interpolation"] = "linear"


def trim_path(entry,start,end):
    segment = deepcopy(entry)
    segment.update(start=start,end=end)
    if not entry.get("keyframes") or entry.get("interpolation")=="static":
        return segment
    if entry["interpolation"]=="ease_in_out":
        samples = range(start,end+1)
    else:
        span = entry["end"]-entry["start"]
        samples = sorted({start,end,*[entry["start"]+round(p["t_norm"]*span)
                         for p in entry["keyframes"] if start<=entry["start"]+
                         round(p["t_norm"]*span)<=end]})
    segment["keyframes"] = [dict(zip(("t_norm","x","y","zoom"),
                               (normalized(segment,f),*pose(entry,f)))) for f in samples]
    segment["interpolation"] = "linear"
    return segment


class Project:
    def __init__(self,path):
        self.path = path
        self.plan = read(path)
        if self.plan.get("version",1)<3:
            raise ValueError("Studio needs a v3 plan")
        baseline = path.with_name("reframe_plan_ai.json")
        self.original = read(baseline) if baseline.is_file() else deepcopy(self.plan)
        self.undo_stack,self.redo_stack = [],[]

    @property
    def entries(self):
        return self.plan["entries"]

    def at(self,frame):
        index = bisect_right(self.entries,frame,key=lambda entry:entry["start"])-1
        if index>=0 and frame<=self.entries[index]["end"]:
            return index
        return None

    def edit(self,change):
        candidate = deepcopy(self.plan)
        change(candidate["entries"])
        if candidate==self.plan:
            return
        save(self.path,candidate)
        self.undo_stack = [*self.undo_stack[-49:],self.plan]
        self.redo_stack.clear()
        self.plan = candidate

    def history(self,undo=True):
        source,target = (self.undo_stack,self.redo_stack) if undo else (self.redo_stack,self.undo_stack)
        if not source:
            return False
        save(self.path,source[-1])
        target.append(self.plan)
        self.plan = source.pop()
        return True

    def update(self,index,change,manual=True):
        def edit(entries):
            change(entries[index])
            if manual:
                entries[index].update(source="manual_ui",approved=False)
        self.edit(edit)

    def set_mode(self,index,mode):
        def edit(entry):
            entry["mode"] = mode
            if mode=="split_stack":
                for name,x in (("top_box",.32),("bottom_box",.68)):
                    entry.setdefault(name,dict(zip(("x","y","zoom"),
                                             clamp_pose(self.plan,x,.5,1.,9/8))))
        self.update(index,edit)

    def split(self,index,frame):
        old = self.entries[index]
        if not old["start"]<frame<=old["end"]:
            return False
        def edit(entries):
            a = trim_path(old,old["start"],frame-1)
            b = trim_path(old,frame,old["end"])
            a.update(source="manual_ui",approved=False)
            b.update(source="manual_ui",approved=False,real_cut=False,id=max(x["id"] for x in entries)+1)
            entries[index:index+1] = [a,b]
        self.edit(edit)
        return True

    def merge(self,index):
        if index+1>=len(self.entries):
            return False
        def edit(entries):
            first,second = entries[index:index+2]
            old_span = max(0,first["end"]-first["start"])
            full_span = max(1,second["end"]-first["start"])
            for p in first.get("keyframes",[]):
                p["t_norm"]*=old_span/full_span
            first.update(end=second["end"],source="manual_ui",approved=False)
            entries.pop(index+1)
        self.edit(edit)
        return True

    def reset(self,index):
        target = self.entries[index]
        def edit(entries):
            replacement = []
            for original in self.original["entries"]:
                start,end = max(original["start"],target["start"]),min(original["end"],target["end"])
                if start<=end:
                    shot = trim_path(original,start,end)
                    shot["real_cut"] = original["start"]==start and original.get("real_cut",False)
                    replacement.append(shot)
            if replacement:
                new_id = max(e["id"] for e in entries)+1
                for offset,shot in enumerate(replacement):
                    shot["id"] = new_id+offset
                entries[index:index+1]=replacement
        self.edit(edit)
